#ifndef _GAMMA33_H_
#define _GAMMA33_H_

#include <AMReX.H>
#include <AMReX_MultiFab.H>

#include <string>

using namespace amrex;

Gpu::HostVector<Real> ComputeTotalEnergyCurrent3(const MultiFab& state,
                                                 const int& n_particles,
                                                 const Real& a,
                                                 const Real& b,
                                                 const Real& c);

Real ComputeGamma33(const Gpu::HostVector<Real>& Jtot3,
                    const Gpu::HostVector<Real>& Jtot3_0);

void InitializeGamma33File(const std::string& filename);

void AppendGamma33(const std::string& filename,
                   const Real& time_lag,
                   const Real& Gamma33,
                   const Real& pressure,
                   const Real& beta);

#endif
