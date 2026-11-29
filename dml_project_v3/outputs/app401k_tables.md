Sample: 9,915 households; 37.1% eligible.

| Learner | theta (US$) | SE | 95% CI | Range across splits | Out-of-fold R2, Y | Out-of-fold R2, D |
| --- | --- | --- | --- | --- | --- | --- |
| Linear regression | 5,889 | 1,530 | [2,890, 8,887] | 5,824 to 6,062 | 0.226 | 0.139 |
| Additive spline | 9,002 | 1,294 | [6,466, 11,539] | 8,821 to 9,243 | 0.264 | 0.157 |
| ReLU network | 9,122 | 1,328 | [6,519, 11,726] | 8,840 to 9,557 | 0.276 | 0.158 |
| ReLU network, alpha grid 0.1 to 1000 | 9,054 | 1,332 | [6,444, 11,664] | 8,642 to 9,365 | 0.275 | 0.156 |

diff_means: 19,559 (HC1 SE 1,413)
ols_linear_controls: 5,896 (HC1 SE 1,524)