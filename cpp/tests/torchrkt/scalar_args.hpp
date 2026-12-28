#pragma once

#include "torchrkt/c_api/scalar.h"

#define REAL(value) (value), 0, TR_SCALAR_REAL
#define INTEGER(value) 0.0, (value), TR_SCALAR_INTEGER
#define NO_SCALAR 0.0, 0, TR_SCALAR_ABSENT
