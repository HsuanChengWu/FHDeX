#include "Gamma33.H"

#include <AMReX_MultiFabUtil.H>

#include <cmath>
#include <cstddef>
#include <fstream>

using namespace amrex;

Gpu::HostVector<Real> ComputeTotalEnergyCurrent3(const MultiFab& state,
                                                 const int& n_particles,
                                                 const Real& a,
                                                 const Real& b,
                                                 const Real& c) {

    BoxArray ba = state.boxArray();
    DistributionMapping dm = state.DistributionMap();
    Box domain = ba.minimalBox().enclosedCells();

    MultiFab local_current(ba,dm,1,0);

    for (MFIter mfi(local_current); mfi.isValid(); ++mfi) {

        const Box& bx = mfi.tilebox();

        const Array4<const Real>& state_fab = state.const_array(mfi);
        const Array4<Real>& local_current_fab = local_current.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            Real p_j = state_fab(i,j,k,1);
            Real r_jm1 = state_fab(i-1,j,k,0);
            Real V_prime_jm1 = a*r_jm1 + b*r_jm1*r_jm1 + c*r_jm1*r_jm1*r_jm1;

            local_current_fab(i,j,k,0) = -p_j * V_prime_jm1;
        });
    }

    Gpu::HostVector<Real> Jtot3 = sumToLine(local_current, 0, 1, domain, 1);
    Real norm = std::sqrt(static_cast<Real>(n_particles));

    for (auto& current : Jtot3) {
        current /= norm;
    }

    return Jtot3;
}

Real ComputeGamma33(const Gpu::HostVector<Real>& Jtot3,
                    const Gpu::HostVector<Real>& Jtot3_0) {

    BL_ASSERT(Jtot3.size() == Jtot3_0.size());

    Real mean_Jtot3 = 0.0;
    Real mean_Jtot3_0 = 0.0;
    Real mean_product = 0.0;

    for (std::size_t i=0; i<Jtot3.size(); ++i) {
        mean_Jtot3 += Jtot3[i];
        mean_Jtot3_0 += Jtot3_0[i];
        mean_product += Jtot3[i] * Jtot3_0[i];
    }

    Real norm = static_cast<Real>(Jtot3.size());
    mean_Jtot3 /= norm;
    mean_Jtot3_0 /= norm;
    mean_product /= norm;

    return mean_product - mean_Jtot3 * mean_Jtot3_0;
}

void InitializeGamma33File(const std::string& filename) {

    std::ofstream out;
    if (ParallelDescriptor::IOProcessor()) {
        out.open(filename, std::ios::out);
        out << "# time_lag Gamma33 Gamma33_minus_P2_over_beta\n";
    }
}

void AppendGamma33(const std::string& filename,
                   const Real& time_lag,
                   const Real& Gamma33,
                   const Real& pressure,
                   const Real& beta) {

    Real Gamma33_delta = Gamma33 - pressure*pressure/beta;

    std::ofstream out;
    if (ParallelDescriptor::IOProcessor()) {
        out.open(filename, std::ios::app);
        out << time_lag << " " << Gamma33 << " " << Gamma33_delta << "\n";
    }
}
