# Third-party notices

The DoubleEnsemble sample-reweighting and shuffle feature-selection procedure in
`atlas/ml_research/models/double_ensemble.py` is adapted from Microsoft Qlib:

- Source: https://github.com/microsoft/qlib/blob/main/qlib/contrib/model/double_ensemble.py
- Paper: Zhang, Li, Shen, Xie, He, Dong, "DoubleEnsemble: A New Ensemble Method Based on Sample Reweighting and Feature Selection for Financial Data Analysis", ICDM 2020
- License: MIT, Copyright (c) Microsoft Corporation

Qlib's `DatasetH`, China-equity handlers, and cross-sectional labels are not included.
The MIT license text is reproduced below.

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Other model families call the published libraries directly (LightGBM, XGBoost, CatBoost, PyTorch) or implement the cited architectures listed in `docs/MODEL_COMPATIBILITY_AUDIT.md`. No bank weights or proprietary strategy files are included.
