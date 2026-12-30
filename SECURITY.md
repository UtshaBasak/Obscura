# Security policy

## Supported versions

Fixes are applied to the latest state of `main` only.

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report them privately through
[GitHub private vulnerability reporting](https://github.com/UtshaBasak/Obscura/security/advisories/new).
Include the commit, a description of the impact and a minimal example without competition data. You
should receive an acknowledgement within 7 days.

## Scope

These are research scripts that run locally on files you provide. Things to know:

- The scripts cache features as pickle files in `work/`. Loading a pickle can run code, so only use
  a `work/` folder that you created yourself.
- Pretrained weights are downloaded from Hugging Face through `torchgeo`.
- Competition data must never be committed. If you find any in this repository, report it privately
  as above.

## Known advisories without a fix

Checked on 2026-12-30; the code does not use the affected functions.

| Package | Advisory | Why it does not apply here |
| --- | --- | --- |
| LightGBM | [GHSA-fhjh-xqqj-cjf5](https://osv.dev/GHSA-fhjh-xqqj-cjf5) | No saved models are loaded and no SHAP values are computed |
| Pillow | [GHSA-rr9w-vmjp-9cg9](https://osv.dev/GHSA-rr9w-vmjp-9cg9) | `ImageMath` is never used |
