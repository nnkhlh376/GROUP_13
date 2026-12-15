# PAk density validation

PAk was compared with DADApy 0.4.0 on 2,000 synthetic Gaussian points with a neighborhood cap of 200 and on all 38,358 SPIR2 points with a cap of 1,000. Both estimators used the same self-excluded Euclidean neighbor graph and intrinsic dimension. The primary comparison used the chi-square threshold at significance level (10^{-6}). A secondary SPIR2 run checked the rounded public threshold of 23.928.

The comparison checked neighborhood sizes, log-density standard errors, and density differences after adding `log(N)` to the reference log densities. It also checked the project solver's residuals and profiled likelihood against frozen criteria. All mandatory and tolerance criteria passed. Both automated outcomes remain `REVIEW_REQUIRED` because the signed density differences correlated with the fitted slope. The investigations explain the reference optimizer's early stopping and the limits of the likelihood-gap diagnostic, including SPIR2 point 34327. These runs evaluate density estimation. Downstream clustering decisions are outside their scope.

DADApy was used exclusively as an external validation reference. The submitted estimator and test suite do not import it. The original validation utilities, records, and execution commands are archived outside the submission repository. The evidence here is a cleaned representation. Summaries, investigations, and logs were edited to remove internal review metadata and local command lines. The manifests record their updated checksums, while the original measurements, frozen criteria, external artifact hashes, and historical source hashes are preserved.

AI assistance was used for implementation and validation support.
