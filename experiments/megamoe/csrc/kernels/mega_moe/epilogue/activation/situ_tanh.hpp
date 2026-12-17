// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

/*
 * SiTUGLU 两段式 tanh：|x| < 0.6 使用多项式路径，其余使用 sigmoid 分解路径。
 * 宏在 SiTUGLU 的 VecScope 内原位展开，保持完整寄存器生命周期和指令顺序。
 */
#define MEGA_MOE_SITUGLU_COMPUTE_TANH_TWOPATH(result, zReg, msk, oneReg, absReg, sqrReg, polyReg, tmpReg, expReg, \
                                              c1Reg, c2Reg, cmpMask)                                              \
    do {                                                                                                          \
        AscendC::Reg::Mul(sqrReg, zReg, zReg, msk);                                                               \
        AscendC::Reg::Muls(polyReg, sqrReg, 0.0157396831f, msk);                                                  \
        AscendC::Reg::Adds(polyReg, polyReg, -0.0523039624f, msk);                                                \
        AscendC::Reg::FusedMulDstAdd(polyReg, sqrReg, c2Reg, msk);                                                \
        AscendC::Reg::FusedMulDstAdd(polyReg, sqrReg, c1Reg, msk);                                                \
        AscendC::Reg::Mul(polyReg, polyReg, sqrReg, msk);                                                         \
        AscendC::Reg::FusedMulDstAdd(polyReg, zReg, zReg, msk);                                                   \
        AscendC::Reg::Muls(expReg, zReg, -2.0f, msk);                                                             \
        AscendC::Reg::Exp(expReg, expReg, msk);                                                                   \
        AscendC::Reg::Adds(expReg, expReg, 1.0f, msk);                                                            \
        AscendC::Reg::Div(tmpReg, oneReg, expReg, msk);                                                           \
        AscendC::Reg::Muls(tmpReg, tmpReg, 2.0f, msk);                                                            \
        AscendC::Reg::Adds(tmpReg, tmpReg, -1.0f, msk);                                                           \
        AscendC::Reg::Abs(absReg, zReg, msk);                                                                     \
        AscendC::Reg::CompareScalar<float, AscendC::CMPMODE::GE>(cmpMask, absReg, 0.60000002384185791016f, msk);  \
        AscendC::Reg::Select(result, tmpReg, polyReg, cmpMask);                                                   \
    } while (0)
