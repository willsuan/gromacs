/*
 * This file is part of the GROMACS molecular simulation package.
 *
 * Copyright 2026- The GROMACS Authors
 * and the project initiators Erik Lindahl, Berk Hess and David van der Spoel.
 * Consult the AUTHORS/COPYING files and https://www.gromacs.org for details.
 *
 * GROMACS is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public License
 * as published by the Free Software Foundation; either version 2.1
 * of the License, or (at your option) any later version.
 *
 * GROMACS is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with GROMACS; if not, see
 * https://www.gnu.org/licenses, or write to the Free Software Foundation,
 * Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA.
 *
 * If you want to redistribute modifications to GROMACS, please
 * consider that scientific software is very special. Version
 * control is crucial - bugs must be traceable. We will be happy to
 * consider code for inclusion in the official distribution, but
 * derived work must not be called official GROMACS. Details are found
 * in the README & COPYING files - if they are missing, get the
 * official version at https://www.gromacs.org.
 *
 * To help us fund GROMACS development, we humbly ask that you cite
 * the research papers on the package. Check out https://www.gromacs.org.
 */
/*! \internal \file
 * \brief Tests of the Ewald net-charge correction.
 * \ingroup module_ewald
 */
#include "gmxpre.h"

#include "gromacs/ewald/ewald.h"

#include <array>

#include <gtest/gtest.h>

#include "gromacs/mdtypes/inputrec.h"
#include "gromacs/mdtypes/md_enums.h"
#include "gromacs/utility/arrayref.h"
#include "gromacs/utility/real.h"
#include "gromacs/utility/vectypes.h"

namespace gmx
{
namespace test
{
namespace
{

TEST(EwaldChargeCorrectionTest, VirialMatchesBoxDerivative)
{
    const std::array<double, 2> charges    = { 1.0, -2.0 };
    auto                        correction = [&charges](const matrix box, tensor virial)
    {
        real dvdl = 0;
        return ewald_charge_correction(nullptr, 1.5, 5.0, charges, 0.25, box, &dvdl, virial);
    };

    matrix box    = { { 3, 0, 0 }, { 0, 4, 0 }, { 0, 0, 5 } };
    tensor virial = {};
    EXPECT_LT(correction(box, virial), 0);

    // A small relative change in a side length gives twice the diagonal
    // virial component as the derivative of the energy with respect to strain.
    const real strain = GMX_DOUBLE ? 1e-5 : 5e-3;
    for (int d = 0; d < DIM; ++d)
    {
        tensor     unused = {};
        const real length = box[d][d];
        box[d][d]         = length * (1 + strain);
        const real plus   = correction(box, unused);
        box[d][d]         = length * (1 - strain);
        const real minus  = correction(box, unused);
        box[d][d]         = length;

        EXPECT_NEAR(2 * virial[d][d], (plus - minus) / (2 * strain), GMX_DOUBLE ? 1e-9 : 1e-4);
        for (int e = 0; e < DIM; ++e)
        {
            if (d != e)
            {
                EXPECT_EQ(virial[d][e], 0);
            }
        }
    }
}

TEST(EwaldTest, ReciprocalSumPreservesChargeCorrection)
{
    t_inputrec ir;
    ir.nkx = ir.nky = ir.nkz = 2;
    gmx_ewald_tab_t           table(ir, nullptr);
    const matrix              box                 = { { 3, 0, 0 }, { 0, 4, 0 }, { 0, 0, 5 } };
    const std::array<RVec, 1> positions           = { RVec(0, 0, 0) };
    const std::array<real, 1> charges             = { 1 };
    std::array<RVec, 1>       forces              = { RVec(0, 0, 0) };
    real                      dvdl                = 0;
    auto                      addReciprocalVirial = [&](tensor virial)
    {
        do_ewald(false,
                 1,
                 1,
                 FreeEnergyPerturbationType::No,
                 positions,
                 forces,
                 charges,
                 {},
                 box,
                 nullptr,
                 1,
                 virial,
                 2,
                 0,
                 &dvdl,
                 &table);
    };

    tensor reciprocal = {};
    addReciprocalVirial(reciprocal);

    // mdrun adds the charge term before computing the reciprocal sum.
    tensor                      total = {};
    const std::array<double, 2> qsum  = { 1, 1 };
    const real correction = ewald_charge_correction(nullptr, 1, 2, qsum, 0, box, &dvdl, total);
    addReciprocalVirial(total);
    for (int d = 0; d < DIM; ++d)
    {
        EXPECT_EQ(total[d][d], reciprocal[d][d] - 0.5_real * correction);
    }
}

} // namespace
} // namespace test
} // namespace gmx
