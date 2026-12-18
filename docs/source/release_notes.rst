=============
Release Notes
=============

2.16.2
------
Release date: Unreleased

* Forecast Operator enhancements:

  * Added independent ``generate_local_explanations`` and ``generate_global_explanations`` controls. Omitted controls inherit ``generate_explanations``; explicit values take precedence.
  * Improved local feature attributions for ARIMA and tree-based forecasts, including baselines for models trained separately for each forecast horizon.

* Forecast Operator explanation output changes:

  * Prophet local explanations now use permutation SHAP with the existing ``explanations_accuracy_mode`` setting. Global explanations continue to use native Prophet components. Local attribution values can therefore differ from previous releases.
  * Local SHAP outputs in ``local_explanations.csv`` and ``ForecastResults.get_local_explanations()`` now include a per-row ``base_value``. Adding it to the feature contributions reconstructs the explained model output, subject to approximation and rounding.
  * Explanations for a timestamp column named ``Date`` now export its feature contribution as ``date_importance``, separately from the forecast timestamp. Consumers of local explanation output should accommodate these additional columns.

* Dependency updates:

  * Raised the minimum Cerberus version to ``1.3.7``.

2.16.1
------
Release date: October 22, 2026

* AI Quick Actions compatibility:
  * Raised the minimum OCI Python SDK version to ``2.187.0`` for native Data Science capacity reservation support.

2.16.0
------
Release date: September 2, 2026

* Python compatibility enhancements:
  * Added support for Python 3.13 and Python 3.14, including compatible dependency constraints and continuous integration coverage. The TensorFlow extra is not supported on Python 3.14 because no compatible stable TensorFlow release is available.
* Regression Operator enhancements:
  * Added batch prediction for unlabeled datasets without requiring Model Catalog registration or Model Deployment, with configurable passthrough columns and output filename.
  * Added per-row local explanations and expanded global explanation output with raw and relative feature importance details.
  * Added Explained Variance and aligned regression metric calculations and output formatting across operator artifacts and reports.
* Regression Operator compatibility changes:
  * ``test_data`` now requires the target column and is reserved for labeled holdout evaluation. Use ``prediction_data`` for unlabeled batch scoring.
  * ``training_metrics.csv`` and ``test_metrics.csv`` now use ``metrics`` and the target column as their column names instead of ``metric`` and ``value``. MAPE now uses the scikit-learn ratio scale instead of a percentage scale, R-squared uses squared Pearson correlation, and SMAPE is rounded to two decimal places. Reported values and automatic model selection can therefore change.
  * ``global_explanations.csv`` now reports source and transformed features, explanation method, raw and relative importance, and rank instead of the previous ``feature`` and ``importance`` columns.
  * Model registration metadata is provided in ``deployment_info.json``; ``model_registration_info.json`` is no longer generated.

2.15.3
------
Release date: July 27, 2026

* Forecast Operator fixes:
  * Fixed ARIMA failures for sparse series when confidence intervals are enabled.
* AI Quick Actions fixes:
  * Fixed Hugging Face model search compatibility with current Hugging Face client behavior.
* Model artifact and runtime fixes:
  * Fixed conda slug and full path resolution for model runtime environments and artifacts.

2.15.2
------
Release date: June 17, 2026

* Forecast Operator enhancements:
  * Fixed ETS and Theta model parameter serialization to avoid crashes when generating model parameter output.
  * Added what-if analysis support for ``auto-select-series`` workflows.
  * Updated ``auto-select`` defaults to exclude AutoMLX and AutoTS unless users explicitly select them.
  * Improved forecasting model behavior and usage guidance, including ``auto-select-series`` selection strategy documentation.
* Regression Operator enhancements:
  * Added SMAPE as a supported error metric.

2.15.1
------
Release date: May 11, 2026

* Operators enhancements:
  * Added a new low-code Regression Operator for supervised tabular regression, with support for ``auto``, ``linear_regression``, ``random_forest``, ``knn``, and ``xgboost`` models.
  * Regression Operator runs can generate predictions, metrics, explanations, HTML reports, serialized model artifacts, and optional OCI Model Catalog and Model Deployment artifacts.
  * Forecast Operator added ``auto-select-series`` to choose a forecasting framework per series using meta-features and a meta-learning selector.
* Packaging enhancements:
  * Added the ``regression`` optional dependency extra for installing the Regression Operator dependencies.

2.15.0
------
Release date: May 1, 2026

* Model deployment input and artifact handling enhancements:
  * ADS-generated scoring artifacts now use JSON-compatible request input handling by default for framework and HuggingFace pipeline templates.
  * Cloudpickle remains supported for trusted model artifact save/load workflows. ADS-generated scoring artifacts and ADS model input deserializers no longer deserialize cloudpickle request payloads.
  * NumPy and TensorFlow request payloads now use non-pickle NumPy buffers by default.
  * PyTorch request tensors now use structured JSON-compatible tensor payloads.
  * Existing generated artifacts loaded through ADS infer their request serializer from ``score.py`` when possible to preserve compatibility.
  * ADS-generated model artifact archives now include a file manifest. Artifact extraction and supported generated model loaders verify manifest/hash metadata when available.
* Conda pack installation enhancements:
  * ``ads opctl conda install`` now validates tar archive member paths and links before extraction.
  * Added coverage for valid archive extraction, absolute paths, path traversal, and link-target handling.
* AI Quick Actions enhancements:
  * Aqua handlers running inside Jupyter now use the standard Jupyter request preparation flow.
  * The standalone Aqua API server now uses explicit standalone and CORS settings instead of patching handler methods at runtime.
* Feature Store package refactor:
  * Removed the legacy bundled Feature Store SDK package, documentation, tests, and Feature Store marketplace operator wiring from ``oracle-ads``.
  * Removed Feature Store specific optional dependency extras and model-save dataset linkage.

2.14.9
------
Release date: March 25, 2026

* Operators: Enhances the forecast operator
* Code refactoring


2.14.8
------
Release date: Feb 23, 2026

* Operators: Enhances the artifact copy functionality
* Code refactoring


2.14.7
------
Release date: Feb 18, 2026

* Model group: Added support for uploading artifacts for homogeneous model groups
* Forecast (what-if serve): Fixed reading model artifacts from Object Storage
* Refactor: Removed direct usage of pkg_resources


2.14.6
------
Release date: Feb 10, 2026

* AI Quick Actions enhancements


2.14.5
------
Release date: Jan 30, 2026

* AI Quick Actions enhancements
  * Fixed Hugging Face model search: previously returned only the first 20 results; now returns up to 100.
  * Improved Shape Recommender: validates supported models and checks the structure of model configuration files.


2.14.4
------
Release date: Jan 21, 2026

* AI Quick Actions enhancements.


2.14.3
------
Release date: Nov 17, 2025

* Fixed a bug with IPython.


2.14.2
------
Release date: Nov 13, 2025

* AI Quick Actions: Added support for custom networking for Model Deployment.


2.14.1
------
Release date: Nov 7, 2025

* AI Quick Actions: Added support for Group Multi-Model Deployment and Stacked Model Deployment.
* AI Quick Actions: Introduced zero-time update for stacked model deployments via CLI.


2.13.21
-------
Release date: Oct 23, 2025
* Support editing multi-model deployment.
* AI Quick Actions fixes and enhancements.


2.13.20
-------
Release date: Sep 29, 2025

* AI Quick Actions fixes and enhancements.


2.13.19
-------
Release date: Sep 10, 2025

* AI Quick Actions enhancements.


2.13.18
-------
Release date: Sep 4, 2025

* AI Quick Actions enhancements.
* MLPipeline: Fixed a bug preventing users from creating a pipeline step with a specific subnet_id.


2.13.17
-------
Release date: Aug 10, 2025

* AI Quick Actions enhancements.

2.13.16
-------
Release date: Jul 16, 2025

* AI Quick Actions enhancements.

2.13.15
-------
Release date: Jul 15, 2025

* Relaxes the version constraint for Matplotlib to improve compatibility with a broader range of environments and dependencies.


2.13.14
-------
Release date: Jul 10, 2025

* Resolve issues with AQUA telemetry reporting


2.13.13
-------
Release date: Jul 10, 2025

* Enhance the AQUA OpenAI-compatible client to support multiple inference endpoints within OCI Model Deployment.
* Add support for time series forecasting models in AQUA.
* Improve the AQUA CLI by adding a policy verification check for operations related to AQUA.
* Introduce support for chat templates in AQUA.


2.13.12
-------
Release date: Jun 18, 2025

* AI Quick Actions: Added support for easy installation of AI Quick Actions extension from JupyterLab and improve telemetry.
* AI Quick Actions: Bug fix while registering HuggingFace models in UI.


2.13.11
-------
Release date: Jun 6, 2025

* AI Quick Actions: Added support for LlamaCpp in the client to enable the new ``predictWithResponseStream`` endpoint for streaming inference.


2.13.10
-------
Release date: Jun 4, 2025

* AI Quick Actions: Enhanced the client to support the new ``predictWithResponseStream`` endpoint for streaming inference.


2.13.9
-------
Release date: May 19, 2025

* Additional precision support in ForecastOperator.
* AI Quick Actions: Use defined-metadata to include configuration for fine-tuned models.
* AI Quick Actions: Support for embedding models in a multi model deployment.
* AI Quick Actions: Fixed a bug in multi-model deployment to use model artifact json directly instead of accessing service bucket when creating a new grouped model.
* AI Quick Actions telemetry improvements and enhancement to use threadpool instead of creating unbounded number of threads for telemetry.
* AI Quick Actions: Support for ``list`` API for compute capacity reservations to onboard Bring-your-own-reservations (BYOR).
* AI Quick Actions: Fixed a bug which now allows multiple parameters for deployment parameters.
* AI Quick Actions: Enhances the model deployment logic for  vLLM architecture version.
* AI Quick Actions: Enhances functionality to retrieve deployment configuration for fine-tuned models.


2.13.8
-------
Release date: April 15, 2025

* AI Quick Actions: Adds support for ``image-text-to-text`` models in multi-model deployment.

2.13.7
-------
Release date: April 14, 2025

* AI Quick Actions: Removing OSS bucket config dependency.
* Fixed a bug in the ADSDataset type inference logic. Resolved an issue where the dataset incorrectly identified column types during automatic type discovery.


2.13.6
-------
Release date: April 7, 2025

* Fixed PII operator report generator script to use the latest code from ``report-creator``.
* AI Quick Actions: Enhance the container family validation for multi-model deployment.


2.13.5
-------
Release date: April 3, 2025

* Added support for OpenAI and AsyncOpenAI clients to enable seamless integration with OCI-based LLM model deployments.
* AI Quick Actions: Enhanced error message handling for clearer diagnostics and improved user experience.
* AI Quick Actions: Introduced support for Multi-Model Deployment, allowing users to deploy multiple models within a single endpoint.


2.13.4
-------
Release date: March 27, 2025

* Added compatibility with Python 3.12.
* Forecast Operator: Introduced auto-select fallback to AutoMLX for faster approximate mode execution.


2.13.3
-------
Release date: March 21, 2025

* Fixed defined tag permission issue when creating AI Quick Action fine-tuning and evaluation.


2.13.2
-------
Release date: March 14, 2025

* Fixed bug in DataScienceModel defined metadata.


2.13.1
-------
Release date: March 13, 2025


* Upgraded OCI SDK to ``v2.148.0`` for improved compatibility and performance.
* Added support to launch the **AI Quick Actions API server** from anywhere using:

  .. code-block:: bash

      python -m ads.aqua.server

* Introduced ``HttpxOCIAuth`` class, enabling HTTPX clients to sign requests using **OCI signers**, ensuring compatibility with **OCI Model Deployment services and LLM models**.
* **Forecast Operator:**

  * Optimized the **auto-select** feature to prevent redundant data re-saving during cross-validation.
  * Implemented **AutoMLx Global Explainer** for enhanced model interpretability.

* **Bug Fixes:**

  * Fixed the Python 3.11 Compatibility. Replaced the deprecated ``cgi.parse_header`` function with a custom **pure-Python implementation** for parsing ``Content-Disposition`` headers.
  * Resolved a **recursion issue** that occurred when creating a new model with the latest **OCI SDK version**.


2.13.0
-------
Release date: Feb 14, 2025

* Fixed bug in DataScienceModel defined metadata where non-predefined metadata keys caused errors.


2.12.11
-------
Release date: Feb 5, 2025

* Fixed bug while loading model configuration in AI Quick Actions.


2.12.10
-------
Release date: Feb 5, 2025

* Support inference container URI to be edited for unverified models in AI Quick Actions.
* Logging improvements for all CRUD operations in AI Quick Actions.
* Expand allowable parameters for fine-tuning operation in AI Quick Actions.
* Allow local model cache delete while registering models in AI Quick Actions.
* Add validation flag ``ignore-model-artifact-check`` to ignore ``config.json`` check while registering model in AI Quick Actions.
* Allow user to watch fine-tuning job run logs in AI Quick Actions when using CLI mode.
* Load base model configuration files by default for verified models in AI Quick Actions.
* Added a framework to support embedding onnx models.
* Added headers parameters for ADS Langchain.
* Addition of ``SessionLogger`` and ``MetricLogger`` AutoGen loggers for logging and reporting.
* Support for a centralized and reusable client for interacting with OCI Model Deployment.
* Bug fix for ADS telemetry logging.
* Set defaults for optional parameters in ChatOCIModelDeploymentVLLM.
* Real-Time What-If Analysis with Model Catalog and Model Deployment Integration.
* Support for AutoMLx internal explainability mode.
* Standardize outputs & report for single-series forecasts without target_category_columns.


2.12.9
-------
Release date: December 18, 2024

* Support freeform and defined tags for resource creation in AI Quick Actions.
* Enhance LangChain Integration to accept the route parameter in the request headers.

2.12.8
-------
Release date: November 27, 2024

* Fixed bugs in the AI Quick Actions Model Deployment for models registered via Object Storage.

2.12.7
-------
Release date: November 20, 2024

* Fixed bugs in the AI Quick Actions Evaluation.

2.12.6
-------
Release date: November 12, 2024

* Support using environment variable to override AI Quick Actions Fine Tuning container image.
* Adding metadata in telemetry error logging for AI Quick Actions.

2.12.5
-------
Release date: November 10, 2024

* Fixed bugs in the AI Quick Actions Evaluation.

2.12.4
-------
Release date: November 7, 2024

* Upgraded automlx to 24.4.0.
* Added support to input DSN in ADW secret to allow for TLS connections.
* Introduced enhancements for AI Quick Actions to support BYOC deployment of embedding models, and additional APIs to update user created models and deployments.

2.12.3
-------
Release date: October 29, 2024

* Added support for private endpoint for Model Deployment.
* Removed tag validation for filtering AI Quick Actions models.
* Added support for BYOC deployment for embedding models via Text Embedding Inference for AI Quick Actions.
* Fixed bugs for GGUF model registration for AI Quick Actions.
* Updates for LLM integration for LangChain and documentation for LLM apps/agents deployment.

2.12.2
-------
Release date: October 18, 2024

* Introduced enhancements for AI Quick Actions.

2.12.1
-------
Release date: October 10, 2024

* Fixed bugs and introduced enhancements for AI Quick Actions.

2.12.0
-------
Release date: October 1, 2024

* Update LangChain Integration to add support for chat model, streaming and async calls.

2.11.19
-------
Release date: September 24, 2024

* Fixed bugs and introduced enhancements for AI Quick Actions.

2.11.18
-------
Release date: September 20, 2024

* Added ``with_artifact()`` in ``ContainerRuntime`` class to support running container job with additional artifact.

2.11.17
-------
Release date: August 9, 2024

* Integration with Huggingface repository

2.11.16
-------
Release date: July 22, 2024

* Support for llama-cpp container for model deployment and evaluation via AI Quick Actions.
* Added web socket support for AI Quick Actions APIs.
* Added Recommender Operator, designed to provide personalised recommendations based on user behaviour and preferences.
* Added apis ``with_image_digest`` and ``with_image_signature_id`` in ``ContainerRuntime`` class.
* Fixed pipeline run logging issue when service logging is not enabled.

2.11.15
-------
Release date: July 3, 2024

* Fixed bugs and introduced enhancements for AI Quick Actions.

2.11.14
-------
Release date: June 27, 2024

* Added compatibility with Python ``3.11``.
* Fixed the bug in model deployment tail logging.

2.11.13
-------
Release date: June 18, 2024

* Update langchain dependencies.
* Support adding and removing artifact in a multi-model setting for model created by reference.


2.11.12
-------
Release date: June 13, 2024

* Fixed bugs and introduced enhancements following our recent release.


2.11.11
-------
Release date: June 11, 2024

* Fixed the bug that led to timeout when loading config files during jupyterlab load.
* Fixed bugs and introduced enhancements following our recent release.


2.11.10
-------
Release date: June 5, 2024

* Support for Bring Your Own Model (BYOM) via AI Quick Actions.
* Introduced enhancements following our recent release.



2.11.9
------
Release date: April 24, 2024

* Fixed bugs and introduced enhancements following our recent release.


2.11.8
------
Release date: April 24, 2024

* Fixed bugs, added realm compatibility check, improved logging and error handling, and added additional telemetry for Aqua.
* Upgraded oci version to 2.125.3


2.11.7
------
Release date: April 18, 2024

* Fixed the bug in ``ADSDataset.show_in_notebook()``.
* Updated langchain version.


2.11.6
------
Release date: April 3, 2024

* Fixed bugs and introduced enhancements following our recent release, which included internal adjustments for future features and updates for the Jupyter Lab 3 upgrade.


2.11.5
------
Release date: March 25, 2024

* Fixed bugs and introduced enhancements following our recent release, which included internal adjustments for future features and updates for the Jupyter Lab 3 upgrade.

2.11.4
------
Release date: March 25, 2024

* Fixed bugs and introduced enhancements following our recent release, which included internal adjustments for future features and updates for the Jupyter Lab 3 upgrade.

2.11.3
------
Release date: March 22, 2024

* Fixed bugs and introduced enhancements following our recent release, which included internal adjustments for future features and updates for the Jupyter Lab 3 upgrade.

2.11.2
------
Release date: March 21, 2024

* Fixed bugs and introduced enhancements following our recent release, which included internal adjustments for future features and updates for the Jupyter Lab 3 upgrade.

2.11.1
------
Release date: March 20, 2024

* Internal changes to support upcoming features and changes in Notebook related to Jupyter Lab 3 upgrade.

2.10.1
------
Release date: February 7, 2024

* Releasing v1 of the Anomaly Detection Operator! The Anomaly Detection Operator is a no-code Anomaly or Outlier Detection solution through the OCI Data Science Platform. It uses dozens of models from Oracle’s own proprietary research and the best of open source. See the ``Anomaly Detection`` Section of the ``AI Operators`` tab for full details (:doc:`link <./user_guide/operators/anomaly_detection_operator/index>`).
* Releasing a new version of the Forecast Operator. This release has faster explainability, improved support for reading from databases, upgrades to the automatic reporting, improved parallelization across all models, and an ability to save models for deferred inference. See the ``Forecast`` Section of the ``AI Operators`` tab for full details (:doc:`link <./user_guide/operators/forecast_operator/index>`).
* Change to the default signer such that it now defaults to ``resource_prinicpal`` on any OCI Data Science resource (for example, jobs, notebooks, model deployments, dataflow).

2.10.0
------
Release date: January 24, 2024

* Improved the progress bar to use the percentage completed of workflow request instead of hardcoded steps.
* Used the service default for ``WEB_CONCURRENCY`` for model deployment.
* Fixed the bug with zipping the model artifacts directory when ``TMPRDIR`` is provided.
* Improved the ``watch()`` method for model deployment to keep streaming logs when the deployment is finished.
* Changed the default log type of watch to both access logs and predict logs.
* Changed the target directory to ``artifact_dir`` instead of temp directory when saving the model artifacts.
* Fixed the mount file system pre-check to check for duplicate ``dest``.
* Fixed duplicate logs in the model deployment consolidated logs.
* Added support for the optional downloading of artifacts in ``GenericModel`` using a ``download_artifact()`` method.
* Set the Data Science service endpoint through the environment variable in ``OCIDataScienceMixin``.
* Made reloading the model to environment as optional at the time of invoking ``GenericModel.from_id()``.
* Mandated the Python version in ``GenericModel.prepare()`` when it can't be resolved.
* Added a print out of the model deployment OCID in the notebook cell when ``deploy()`` is called.

2.9.1
-----
Release date: December 6, 2023

* Added support for deploying LangChain application as OCI Model Deployment.
* Added support for using HuggingFace Evaluation as LLM guardrail.
* Added deployment support for RetrievalQA when using OpenSearchVectorSearch or FAISS vector DB as retriever.
* Added reload parameters in ``GenericModel.save()`` to provide option to not reload score.py.
* Fixed a bug in model deployment progress bar due to fixed number of steps.
* Fixed a bug in ``ads opctl build-image job-local`` command.

2.9.0
-----
Release date: November 16, 2023

* Introducing AI Forecast Operator. Learn more about Operators in the "Operators" section of the :doc:`docs <./user_guide/operators/index>`.
* Introducing PII Operator which aims to detect and redact Personal Identifiable Information in data.
* Fixed a bug with the ``opctl conda create`` and ``opctl conda publish`` commands to ensure functionality on M1 and M2 local machines.
* Fixed a bug with failed model deployment return value.
* Fixed a bug when sorting logs for jobs and model deployment.

2.8.11
------
Release date: October 18, 2023

* Added support to mount file systems in Data Science notebook sessions and jobs.
* Added support to cancel all job runs in the ADS ``api`` and ``opctl`` commands.
* Updated ``ads.set_auth()`` to use both ``config`` and ``signer`` when provided.
* Fixed a bug when initializing distributed training artifacts with "Ray" framework.

2.8.10
------
Release date: September 27, 2023

* Improved the ``LargeArtifactUploader`` class to understand OCI paths to upload model artifacts to the model catalog by reference.
* Removed ``ADSDataset`` runtime dependency on ``geopandas``.
* Fixed a bug in the progress bar during model registration.
* Fixed a bug where session variable could be referenced before assignment.
* Fixed a bug with model artifact save.
* Fixed a bug with pipelines step.

2.8.9
-----
Release date: September 5, 2023

* Upgraded the ``scikit-learn`` dependency to ``>=1.0``.
* Upgraded the ``pandas`` dependency to ``>1.2.1,<2.1`` to allow you to use ADS with pandas 2.0.
* Implemented multi-part upload in the ``ArtifactUploader`` to upload model artifacts to the model catalog.
* Fixed the "Attribute not found" error, when ``deploy()`` called twice in ``GenericModel``.
* Fixed the fetch of the security token, when the relative path for the ``security_token_file`` is provided (used in session token-bases authentication).

2.8.8
-----
Release date: July 27, 2023

* Added ``PyTorchDistributed`` runtime option for Data Science jobs to add support for training large language models with PyTorch.
* Added options to configure flexible shape in ``opctl``.
* Refactored ``deploy()`` in ``GenericModel`` to prioritize the parameters.
* Fixed the ``opctl`` commands delete/cancel/watch/activate/deactivate commands to add missing parameter options.
* Fixed the ``opctl`` commands to call run to start an ML job when no YAML is specified.
* Deprecated the ``DatasetFactory`` class, and refactored the code.

2.8.7
-----
Release date: June 22, 2023

* Added support for leveraging pools in the Data Flow applications.
* Added support for token-based authentication.
* Revised help information for ``opctl`` commands.

2.8.6
-----
Release date: June 13, 2023

* Resolved an issue in ``ads opctl build-image job-local`` when the build of ``job-local`` would get stuck. Updated the Python version to 3.8 in the base environment of the ``job-local`` image.
* Fixed a bug that prevented the support of defined tags for Data Science job runs.
* Fixed a bug in the ``entryscript.sh`` of ``ads opctl`` that attempted to create a temporary folder in the ``/var/folders`` directory.
* Added support for defined tags in the Data Flow application and application run.
* Deprecated the old :py:class:`~ads.model.ModelDeploymentProperties` and  :py:class:`~ads.model.ModelDeployer`  classes, and their corresponding APIs.
* Enabled the uploading of large size model artifacts for the :py:class:`~ads.model.ModelDeployment` class.
* Implemented validation for shape name and shape configuration details in Data Science jobs and Data Flow applications.
* Added the capability to create ``ADSDataset`` using the Pandas accessor.
* Provided a prebuilt watch command for monitoring Data Science jobs with ``ads opctl``.
* Eliminated the legacy ``ads.dataflow`` package from ADS.

2.8.5
-----
Release date: May 17, 2023

* Added support for ``key_content`` attribute in ``ads.set_auth()`` for the API KEY authentication.
* Fixed bug in :py:class:`~ads.evaluations.statistical_metrics.ModelEvaluator` when it returned incorrect ROC AUC characteristics.
* Fixed bug in ``ADSDataset.suggest_recommendations()`` API, when it returned an error if the target wasn't specified.
* Fixed bug in ``ADSDataset.auto_transform()`` API, when an incorrect sampling was suggested for imbalanced data.

2.8.4
-----
Release date: May 5, 2023

* Added support for creating ADSDataset from pandas dataframe.
* Added support for multi-model deployment using Triton.
* Added support for model deployment local testing in ``ads opctl`` CLI.
* Added support in ``ads opctl`` CLI to generate starter YAML specification for the Data Science Job, Data Flow Application, Data Science Model Deployment and ML Pipeline services.
* Added support for invoking model prediction locally with ``predict(local=True)``.
* Added support for attaching customized score.py when preparing model.
* Added status check for model deployment delete/activate/deactivate APIs.
* Added support for training and verifying SparkPipelineModel in Dataflow.
* Added support for generating score.py for GPU model deployment.
* Added support for setting defined tags in Data Science jobs.
* Improved model deployment progress bar.
* Fixed bug when using ``ads opctl`` CLI to run jobs locally.
* Fixed bug in Dataflow magic when using archive_uri in dataflow config.

2.8.3
-----
Release date: March 22, 2023

* Added support for custom containers (Bring Your Own Container or BYOC) and environment variables for :py:class:`~ads.model.GenericModel`.
* Added default values for configuring parameters in :py:class:`~ads.model.ModelDeployment`, such as default flex shape, ocpus, memory in gbs, bandwidth, and instance count.
* Added support for :py:class:`~ads.jobs.NotebookRuntime` to use directory as job artifact.
* Added support for :py:class:`~ads.jobs.PythonRuntime` and :py:class:`~ads.jobs.GitPythonRuntime` to use shell script as entrypoint.

2.8.2
-----
Release date: March 2, 2023

* Remove support for Python 3.7.
* Improved the DataScienceMode.create() to support timeout argument and auto extract region from the signer and signer config.
* Support Jupyter Notebook as ``entrypoint`` when defining Data Science jobs with ``PythonRuntime`` and ``GitPythonRuntime``.
* Support environment variable substitution in Data Science job names and output URI.
* Support JSON serialization of list/dictionary when assigning them as Data Science jobs environment variables.
* Support saving the notebook to output URI even if the job run failed when running a Data Science job using ``NotebookRuntime``.
* Added ``job.build()`` method to Data Science job to load default values from environment.
* Added ``DataScienceJob.fast_launch_shapes()`` method to list fast launch shapes available for Data Science job.
* Added :doc:`HuggingFacePipelineModel <./user_guide/model_registration/frameworks/huggingfacemodel>` class to support prepare, save, deploy and predict for HuggingFace pipelines.
* Updated Data Science job run YAML representation to include configurations inherited from the job.
* Fixed custom conda environment not showing in Data Science Job YAML specification.
* Fixed an issue where model saving was failing in notebook session without ipywidgets installed.
* Fixed "Unknown archive format" error in ads.jobs.PythonRuntime, when the source code folder name ends with "zip". List of supported archive files are: "zip", "tar.gz", "tar" and "tgz".

2.8.1
-----
Release date: February 16, 2023

* Fixed a bug for ``ads opctl run`` when ``--auth`` flag is passed and image is built by ADS.
* Fixed a bug in  ``GenericModel.save()`` when the work requests are not successfully populated.
* Fixed a bug in ``DataScienceModel.create()`` to when the provenance metadata is not provided.

2.8.0
-----
Release date: January 25, 2023

* Added support for the :doc:`machine learning pipelines <./user_guide/pipeline/index>` feature.
* Fixed a bug in ``fetch_training_code_details()``. When git commit is empty string, set it as None to avoid service error.
* Fixed a bug in ``fetch_training_code_details()``. Use the folder of ``training_script_path`` as the artifact directory, instead of ``.``.

2.7.3
-----
Release date: January 18, 2023

* Added support for the :doc:`model version set <./user_guide/model_registration/model_version_set>` feature.
* Added ``--job-info`` option to ``ads opctl run`` CLI to save job run information to a YAML file.
* Added the `AuthContext <./ads.common.html#ads.common.auth.OCIAuthContext>`__ class. It supports API key configuration, resource principal, and instance principal authentication. In addition, predefined signers, callable signers, or API keys configurations from specified locations.
* Added `restart_deployment() <./ads.model.html#ads.model.generic_model.GenericModel.restart_deployment>`__ method to the :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes. Update model deployment associated with the model.
* Added `activate() <./ads.catalog.html#ads.catalog.model.Model.activate>`__ and `deactivate() <./ads.catalog.html#ads.catalog.model.Model.deactivate>`__ method to the `model deployment <./ads.model_deployment.html#ads.model.deployment.model_deployment.ModelDeployment>`__ classes.
* Fixed a bug in ``to_sql()``. The string length for the column created in Oracle Database table was counting characters, not bytes.
* Fixed a bug where any exception that occurred in a notebook cell printed "ADS Exception" even if the ADS code was not responsible for the error.

2.7.2
-----
Release date: December 20, 2022

* Fixed a bug in ADS jobs. The ``job_run.watch()`` method sometimes threw an exception due to an unexpected logging parameter.


2.7.1
-----
Release date: December 14, 2022

* Fixed a bug with ads.set_auth('resource_principal') - https://github.com/oracle/accelerated-data-science/issues/38

2.7.0
-----
Release date: December 7, 2022

* Fixed a bug in ``GenericModel.prepare``. The ``.model-ignore`` file was not included in the ``Manifest.in``.

2.6.9
-----
Release date: December 7, 2022

* Added compatibility with Python ``3.10``.
* Added `update_deployment() <./ads.model.html#id19>`__ method to the :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes. Update model deployment associated with the model.
* Added `from_id() <./ads.model.html#id2>`__ method to the :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes. Load existing model by OCID directly from the OCI Models and OCI Model Deployment.
* Added :doc:`upload_artifact() <./user_guide/model_registration/model_artifact.html#export-model-artifact-to-object-storage>` to the :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes. Upload model artifacts to Object Storage.
* Added `update() <./ads.model.html#ads.model.generic_model.GenericModel.update>`__ method to the :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes. Update the model metadata for the registered model.
* Added ``config``, ``signer``, ``signer_callable`` attributes to the ``ads.set_auth()`` to support additional signers.
* Added support for ``Instance Principals`` authentication for the ``ads opctl conda publish`` and ``ads opctl conda install`` commands.
* Added an option for ``PyTorchModel`` framework allowing to serialize model in a ``TorchScript`` format.
* Added an option to import :doc:`framework-specific <./user_guide/model_registration/framework_specific_instruction>` classes directly from the ``ads.model`` package. Example: ``from ads.model import LightGBMModel, GenericModel``.
* Fixed a bug in ADSDataset ``get_recommendations`` when imbalanced correction depends on classes alpha order.
* Fixed a bug in ADS jobs. The shape configuration details were incorrectly extracted from a notebook session.
* Fixed a bug to replace the use of a deprecated API with latest API in the Model Evaluation module.

Following modules are marked as deprecated:

* ``ads.catalog.model.py``.
* ``ads.catalog.notebook.py``
* ``ads.catalog.project.py``
* ``ads.catalog.summary.py``


2.6.8
-----
Release date: October 29, 2022

* Fixed a bug in ``ads.dataset.helper`` to support Python 3.8 and Python 3.9.


2.6.7
-----
Release date: October 27, 2022

* Fixed a bug in ``PyTorchModel``. The ``score.py`` failed when ``torch.Tensor`` was used as input data.
* Fixed a bug in ``ads opctl conda publish`` command.
* Added support for flexible shapes for Data Flow Jobs.
* Loading a model from Model Catalog (``GenericModel.from_model_catalog()``) and Model Deployment (``GenericModel.from_model_deployment()``) no longer requires a model file name.
* Switched from using ``cx_Oracle`` interface to the ``oracledb`` driver to connect to Oracle Databases.
* Added support for image attribute for the ``PyTorchModel.predict()`` and ``TensorFlowModel.predict()`` methods. Images can now be directly passed to the model Deployment predict.

The following APIs are deprecated:

* OracleAutoMLProvider

2.6.6
-----
Release date: October 7, 2022

* Added ``SparkPipelineModel`` model serialization class for fast and easy model deployment.
* Added support for flexible shapes for Jobs and Model Deployments.
* Added support for ``freeform_tags`` and ``defined_tags`` for Model Deployments.
* Added the ``populate_schema()`` method to the ``GenericModel`` class. Populate input and output schemas for model artifacts.
* The ``ADSString`` was added to the Feature types system. Use the enhanced string class functionalities such as regular expression (RegEx) matching and natural language parsing within Pandas dataframes and series.
* Saving model does not require iPython dependencies

Following APIs are deprecated:

* DatasetFactory.open
* ADSModel.prepare
* ads.common.model_export_util.prepare_generic_model

2.6.5
-----
Release date: September 16, 2022

* OCI SDK updated from version ``2.59.0`` to version ``2.82.0``.

2.6.4
-----
Release date: September 14, 2022

* Added support for large models with artifact size between 2 and 6 GB. The large models can be saved to the Model Catalog, downloaded from the Model Catalog, and deployed as a Model Deployment resource.
* Added ``delete()`` method to the ``GenericModel`` class. Deletes models and associated model deployments.
* The Model Input Schema is improved to return features sorted by the ``order`` attribute.
* Added user-friendly default names for created Jobs, Model Deployments, and Models.

2.6.3
-----

Release date: August 4, 2022

* Deprecated the ``ads.dataflow.DataFlow`` class. It has been superseded by the ``ads.jobs.DataFlow`` class.
* Added ``prepare_save_deploy()`` method to the ``GenericModel`` class. Prepare model artifacts and deploy the model with one command.
* Added support for binary payloads in model deployment.
* Updated ``AutoMLModel``, ``GenericModel``, ``LightgbmModel``, ``PyTorchModel``, ``SklearnModel``, ``TensorflowModel``, and ``XgboostModel`` classes to support binary payloads in model deployment.
* The maximum runtime for a Job can be limited with the ``with_maximum_runtime_in_minutes()`` method in the ``CondaRuntime``, ``DataFlowNotebookRuntime``, ``DataFlowRuntime``, ``GitPythonRuntime``, ``NotebookRuntime``, and ``ScriptRuntime`` classes.
* The ``ads.jobs.DataFlow`` class supports Published conda environments.

2.6.2
-----

Release date: June 21, 2022

* Added ``from_model_deployment()`` method to the ``GenericModel`` class. Now you can load a model directly from an existing model deployment.
* Moved dependencies from being default into optional installation groups:

    * ``all-optional``
    * ``bds``
    * ``boosted``
    * ``data``
    * ``geo``
    * ``notebook``
    * ``onnx``
    * ``opctl``
    * ``optuna``
    * ``tensorflow``
    * ``text``
    * ``torch``
    * ``viz``

  Use ``python3 -m pip install "oracle-ads[XXX]"`` where XXX are the group names.

2.6.1
-----

Release date: June 1, 2022

* Added support for running a container as jobs using ``ads.jobs.ContainerRuntime``.
* The ``ModelArtifact`` class is deprecated. Use the model serialization classes (``GenericModel``, ``PyTorchModel``, ``SklearnModel``, etc.).

2.5.10
------

Release date: May 6, 2022

* Added ``BDSSecretKeeper`` to store and save configuration parameters to connect to Big Data service to the vault.
* Added the ``krbcontext`` and ``refresh_ticket`` functions to configure Kerberos authentication for the Big Data service.
* Added authentication options to logging APIs to allow you to pass in the OCI API key configuration or signer.
* Added the configuration file path option in the ``set_auth`` method. This allows you to change the path of the OCI configuration.
* Fixed a bug in AutoML for Text datasets.
* Fixed bug in ``import ads.jobs`` to notify users installing ADS optional dependencies.
* Fixed a bug in the generated ``score.py`` file, where Pandas dataframe's dtypes changed when deserializing. Now you can recover it from the input schema.
* Updated requirements to oci>=2.59.0.

2.5.9
-----

Release date: April 4, 2022

* Added framework-specific model serialization to add more inputs to the generated ``score.py`` file.
* Added the following framework-specific classes for fast and easy model deployment:

    * ``AutoMLModel``
    * ``SKlearnModel``
    * ``XGBoostModel``
    * ``LightGBMModel``
    * ``PyTorchModel``
    * ``TensorFlowModel``

* Added the ``GenericModel`` class for frameworks not included in the preceding list:
* You can now prepare, verify, save and deploy your models using the methods in these new classes:

    * ``.prepare()``: Creates `score.py <https://docs.oracle.com/iaas/data-science/using/model_score_py.htm>`__, runtime.yaml, and schema files for model deployment purpose, and adds the model artifacts to the model catalog.
    * ``.verify()``: Helps test your model locally, before deploying it from the model catalog to an endpoint.
    * ``.save()``: Saves the model and model artifacts to the model catalog.
    * ``.deploy()``: Deploys a model from the model catalog to a REST endpoint.
    * ``.predict()``: Calls the endpoint and creates inferences from the deployed model.
* Added support to create jobs with managed egress.
* Fixed bug in jobs, where log entries were being dropped when there were a large number of logs in a short period of time. Now you can list all logs with ``jobwatch()``.

2.5.8
-----

Release date: March 3, 2022

* Fixed bug in automatic extraction of taxonomy metadata for ``Sklearn`` models.
* Fixed bug in jobs ``NotebookRuntime`` when using non-ASCII encoding.
* Added compatibility with Python ``3.8`` and ``3.9``.
* Added an enhanced string class, called ``ADSString``. It adds functionality such as regular expression (RegEx) matching, and natural language processing (NLP) parsing. The class can be expanded by registering custom plugins to perform custom string processing actions.

2.5.7
-----

Release date: February 4, 2022

* Fixed bug in Data Flow ``Job`` creation.
* Fixed bug in ADSDataset ``get_recommendations`` raising ``HTML is not defined`` exception.
* Fixed bug in jobs ``ScriptRuntime`` causing the parent artifact folder to be zipped and uploaded instead of the specified folder.
* Fixed bug in ``ModelDeployment`` raising ``TypeError`` exception when updating an existing model deployment.

2.5.6
-----

Release date: January 21, 2022

* Added support for the ``storage_options`` parameter in ADSDataset ``.to_hdf()``.
* Fixed error message to specify ``overwrite_script`` or ``overwrite_archive`` option in ``data_flow.create_app()``.
* Fixed output of multiclass evaluation plots when ``ADSEvaluatior()`` class uses a non-default ``legend_labels`` option.
* Added support to connect to an Oracle Database that does not require a wallet file.
* Added support to read and write from MySQL using ADS DataFrame APIs.

2.5.5
-----

Release date: December 9, 2021

* Fixed bug in model artifact ``prepare()``, ``reload()``, and ``prepare_generic_model()`` raising ``ONNXRuntimeError`` caused by the mismatched version of ``skl2onnx``.

2.5.4
-----

Release date: December 3, 2021

The following features were added:

* Added support to read exported dataset from the consolidated export file for the Data Labeling service.

Following fixes were added:

* The ``DaskSeries`` class was marked as deprecated.
* The ``DaskSeriesAccessor`` class was marked as deprecated.
* The ``MLRuntime`` class was marked as deprecated.
* The ``ADSDataset.ddf`` attribute was marked as deprecated.

2.5.3
-----

Release date: November 29, 2021

The following features were added:

* Moved ``fastavro``, ``pandavro`` and ``openpyxl`` to an optional dependency.
* Added the ability to specify the output annotation format to be ``spacy`` for the Entity Extraction dataset or ``yolo`` for the Object Detection dataset in the Data Labeling service.
* Added support to load labeled datasets from OCI Data Labeling, and return the Pandas dataframe or generator formats in the Data Labeling service.
* Added support to load labeled datasets by chunks in the Data Labeling service.

2.5.2
-----

Release Notes: November 17, 2021

The following features were added:

* Added support to manage credentials with the OCI Vault service for ``ADB`` and ``Access Tokens``.
* Improved model introspection functionality. The ``INFERENCE_ENV_TYPE`` and ``INFERENCE_ENV_SLUG`` parameters are no longer required.
* Updated ADS dependency requirements. Relaxed the versions for the ``scikit-learn``, ``scipy`` and ``onnx`` dependencies.
* Moved ``dask``, ``ipywidget`` and ``wordcloud`` to an optional dependency.
* The ``Boston Housing`` dataset was replaced with an alternative one.
* Migrated ``ADSDataset`` to use Pandas instead of Dask.
* Deprecated ``MLRuntime``.
* Deprecated ``resource_analyze`` method.
* Added support for magic commands in notebooks when they run in a Job.
* Added support to download notebook and output after running it in a Job.

2.5.0
-----

Release notes: October 20, 2021

The following features related to the Data Labeling service were added:

* Integrating with the Oracle Cloud Infrastructure Data Labeling service.
* Listing labeled datasets in the Data Labeling service.
* Exporting labeled datasets into Object Storage.
* Loading labeled datasets in the Pandas dataframe or generator formats.
* Visualizing the labeled entity extraction and object detection data.
* Converting the labeled entity extraction and object detection data to the Spacy and YOLO formats respectively.

2.4.2
-----

The following improvements were effected:

* Improve ads import time.
* Fix the version of the ``jsonschema`` package.
* Update ``numpy`` deps to >= 1.19.2 for compatibility with ``TensorFlow 2.6``.
* Added progress bar when creating a Data Flow application.
* Fixed the file upload path in Data Flow.
* Added supporting tags when saving model artifacts to the model catalog.
* Updated Model Deployment authentication.
* Specify spark version in ``prepare_app()`` now works.
* Run a Job from a ZIP or folder.

This release has the following bug fixes:

* Fixed the default ``runtime.yaml`` template generated outside of a notebook session.
* ``Oracle DB mixin`` the batch size parameter is now passed downstream.
* ``ADSModel.prepare()`` and ``prepare_generic_model()`` force_overwrite deletes user-created folders.
* ``prepare_generic_model`` fails to create a successful artifact when taxonomy is extracted.

2.4.1
-----

Release notes: September 27, 2021

The following dependencies were removed:

* ``pyarrow``
* ``python-snappy``


2.4.0
-----

Release notes: September 22, 2021

The Data Science jobs feature is introduced and includes the following:

* Data Science jobs allow data scientists to run customized tasks outside of a notebook session.
* Running Data Science jobs and Data Flow applications through unified APIs by configuring job infrastructure and runtime parameters.
* Configuring various runtime configurations for running code from Python/Bash script, packages including multiple modules, Jupyter notebook, or a Git repository.
* Monitoring job runs and streaming log messages using the Logging service.

2.3.4
-----

Release notes: September 20, 2021

This release has the following bug fixes:

* ``prepare_generic_model`` fails when used outside the Data Science notebook session
* ``TextDatasetFactory`` fails when used outside the Data Science notebook session

2.3.3
-----

Release notes: September 17, 2021

* Removed dependency on plotly.
* print_user_message replaced with logger.

2.3.1
-----

Release notes: August 3, 2021

This release of the model catalog includes these enhancements:

* Automatic extraction of model taxonomy metadata that lets data scientists document the use case, framework, and hyperparameters of their models.
* Improvement to the model provenance metadata, including a reference to the model training resource (notebook sessions) by passing in the ``training_id`` to the ``.save()`` method.
* Support for custom metadata which lets data scientists document the context around their models, automatic extraction references to the conda environment used to train the model, the training and validation datasets, and so on.
* Automatcal extraction of the model input feature vector and prediction schemas.
* Model introspection tests that are run on the model artifact before the model is saved to the model catalog. Model introspection validates the artifact against a series of common issues and errors found with artifacts. These introspection tests are part of the model artifact code template that is included.

Feature type is an additional added module which includes the following functionality:

* Support for Exploratory Data Analysis  including feature count, feature plot, feature statistics, correlation, and correlation plot.
* Support for the feature type manager that provides the tools to manage the handlers used to drive the feature type system.
* Support for the feature type validators that are a way of performing data validation and also allow a feature type to be dynamically extended so that the data validation process can be reproducible and shared across projects.
* Support for feature type warnings that allow you to automate the process of checking for data quality issues.

2.2.1
-----

Release notes: May 7, 2021

Improvements include:

* Requires Pandas >- 1.2 and Python == 3.7.
* Upgraded the scikit-learn dependency to 0.23.2.
* Added the ADSTextDataset and the ADS Text Extraction Framework.
* Updated the  ``ADSTuner`` method ``.tune()`` to allow asynchronous tuning, including the ability to halt, resume, and terminate tuning operations from the main process.
* Added the ability to load and save ``ADSTuner`` tuned trials to Object Storage. The tuning progress can now be saved and loaded in a different ``ADSTuner`` object.
* Added the ability to update the ``ADSTuner`` tuning search space. Hyperparameters can be changed and distribution ranges modified during tuning.
* Updated plotting functions to plot in real-time while ``ADSTuner`` asynchronous tuning operations proceed.
* Added methods to report on the remaining budget for running ``ADSTuner`` asynchronous tuner (trials and time-based budgets).
* Added a method to report the difference between the optimal and current best score for ``ADSTuner`` tuning processes with score-based stopping criteria.
* Added caching for model loading method to avoid model deserialization each time the predict method is called.
* Made the list of supported formats in ``DatasetFactory.open()`` more explicit.
* Moved the ``ADSEvaluator`` caption to above the table.
* Added a warning message in the ``get_recommendations()`` method when no recommendations can be made.
* Added a parameter in ``print_summary()`` to display the ranking table only.
* ``list_apps`` in the ``DataFlow`` class supports the optional parameter ``compartment_id``.
* An exception occurs when using SVC or KNN on large datasets in ``OracleAutoMLProvider``.
* Speed improvements in correlation calculations.
* Improved the name of the y-axis label in ``feature_selection_trials()``.
* Automatically chooses the y-label based on the ``score_metric`` set in ``train`` if you don't set it.
* Increased the default timeout for uploading models to the model catalog.
* Improved the module documentation.
* Speed improvements in ``get_recommendations()`` on wide datasets.
* Speed improvements in ``DatasetFactory.open()``.
* Deprecated the ``frac`` keyword from ``DatasetFactory.open()``.
* Disabled writing ``requirements.txt`` when ``function_artifacts = False``.
* Pretty printing of specific labels in ``ADSEvaluator.metrics``.
* Removed the global setting as the only mechanism for choosing the authentication in ``OCIClientFactory``.
* Added the ability to have defaults and to provide authentication information while instantiating a Provider Class.
* Added a larger time buffer for the ``plot_param_importance`` method.
* Migrated the ``DatasetFactory`` reading engine from Dask to Pandas.
* Enabling Pandas to read lists and glob of files.
* ``DatasetFactory`` now supports reading from Object Storage using ``ocifs``.
* The ``DatasetFactory`` URI pattern now supports namespaces and follows the HDFS Connector format.
* The ``url()`` method can generate PARs for Object Storage objects.
* ``DatasetFactory`` now has caching for Object Storage operations.

The following issues were fixed:

* Issue with multipart upload and download in ``DatasetFactory``.
* Issues with log level in ``OracleAutoMLProvider``.
* Issue with ``fill_value`` when running ``get_recommendations()``.
* Issue with an invalid training path when saving model provenance.
* Issue with errors during model deletion.
* Issues with deep copying ``ADSData``.
* Evaluation plot KeyError.
* Dataset ``show_in_notebook`` issue.
* Inconsistency in preparing ``ADSModels`` and generic models.
* Issue with ``force_overwrite`` in ``prepare_generic_model`` not being properly triggered.
* Issue with ``OracleAutoMLProvider`` failing to ``visualize_tuning_trials``.
* Issues with ``model_prepare`` trying to do feature transforms on keras and pytorch models.
* Erroneous creation of ``__pychache__``.
* The ``AttributeError`` message when an ``ApplicationSummary`` or ``RunSummary`` object is being displayed in a notebook.
* Issues with newer versions of Dask breaking ``DatasetFactory``.

AutoML is upgraded to AutoML v1.0 and the changes include:

* Switched to using Pandas Dataframes internally. AutoML now uses Pandas dataframes internally instead of Numpy dataframes, avoiding needless conversions.
* Pytorch is now an optional dependency. If Pytorch is installed, AutoML automatically considers multilayer perceptrons in its search. If Pytorch is not found, deep learning models are ignored.
* Updated the Pipeline interface to include ``train()``, which runs all the pipeline stages though doesn't do the final fitting of the model ( ``fit()`` API should be used if the final fit is needed).
* Updated the Pipeline interface to include ``refit()`` to allow you to refit the pipeline to an updated dataset without re-running the full pipeline again. We recommend this for advanced users only. For best results, we recommended that you rerun the full pipeline when the dataset changes.
* AutoML now reports memory usage for each trial as a part of its trial attributes. This information relies on the maximum resident size metric reported by Linux, and can sometimes be unreliable.
* ``holidays`` is now an optional dependency. If ``holidays`` is installed, AutoML automatically uses it to add ``holidays`` as a feature for engineering datetime columns.
* Added support for Anomaly Detection and Forecasting tasks (experimental).
* Downcast dataset to reduce pipeline training memory consumption.
* Set numpy BLAS parallelism to 1 to avoid CPU over subscription.
* Created interactive example notebooks for all supported tasks (classification, regression, anomaly detection, and forecasting), see http://automl.oraclecorp.com/.
* Other general bug fixes.

MLX is upgraded to MLX v1.1.1 the changes include:

* Upgrading to Python 3.7
* Upgrading to support Numpy >= 1.19.4
* Upgrading to support Pandas >= 1.1.5
* Upgrading to support Scikit-learn >= 0.23.2
* Upgrading to support Statsmodel >= 0.12.1
* Upgrading to support Dask >= 2.30.0
* Upgrading to support Distributed >= 2.30.1
* Upgrading to support Xgboost >= 1.2.1
* Upgrading to support Category_encoders >= 2.2.2
* Upgrading to support Tqdm >= 4.36.1
* Fixed imputation issue when columns are all NaN.
* Fixed WhatIF internal index-reference issue.
* Fixed rare floating point problem in FD/ALE explainers.


January 13, 2021
-----------------

* A full distribution of this release of ADS is found in the General Machine Learning for CPU and GPU environments. The Classic environments include the previous release of ADS.
* A distribution of ADS without AutoML and MLX is found in the remaining environments.
* ``DatasetFactory`` can now download files first before opening them in memory using the ``.download()`` method.
* Added support to archive files in creating Data Flow applications and runs.
* Support was added for loading Avro format data into ADS.
* Changed model serialization to use ONNX by default when possible on supported models.
* Added ``ADSTuner``, which is a framework and model agnostic hyperparmater optimizer, use the ``adstuner.ipynb`` notebook for examples of how to use this feature.
* Corrected the ``up_sample()`` method in ``get_recommendations()`` so that it does not fail when all features are categorical. Up-sampling is possible for datasets containing continuous and categorical features.
* Resolved issues with serializing ``ndarray`` objects into JSON.
* A table of all of the ADS notebook examples can be found in our service documentation: `Oracle Cloud Infrastructure Data Science <https://docs.cloud.oracle.com/en-us/iaas/data-science/using/use-notebook-sessions.htm#conda_understand_environments>`__
* Changed ``set_documentation_mode`` to false by default.
* Added unit-tests related to the dataset helper.
* Fixed the ``_check_object_exists`` to handle situations where the object storage bucket has more than 1000 objects.
* Added option ``overwrite_script`` in the ``create_app()`` method to allow a user to override a pre-existing file.
* Added support for newer fsspec versions.
* Added support for the C library Snappy.
* Fixed issue with uploading model provenance data due to inconsistency with OCI interface.
* Resolved issue with multiple versions of Cryptography being installed when installing fbprophet.

AutoML is upgraded to AutoML v0.5.2 and the changes include:

* AutoML is now distributed in the General Machine Learning and Data Exploration conda environments.
* Support for ONNX. AutoML models can now be serialized using ONNX by calling the ``to_onnx()`` API on the AutoML estimator.
* Pre-processing has been overhauled to use ``sklearn`` pipelines to allow serialization using ONNX. Numerical, categorical, and text columns are supported for ONNX serialization. Datetime and time series columns are not supported.
* Torch-based deep learning models, TorchMLPClassifier and TorchMLPRegressor, have been added.
* GPU support for XGBoost and torch-based models have been added. This is disabled by default and can be enabled by passing in ``‘gpu_id’: ‘auto’`` in ``engine_opts`` in the constructor. ONNX serialization for GPUs has not been tested.
* Adaptive sampling’s learning curve has been smoothened. This allows adaptive sampling to converge faster on some datasets.
* Improvements to ranking performance in feature selection were added. Feature selection is now much faster on large datasets.
* The default execution engine for AutoML has been switched to Dask. You can still use the Python multiprocessing by passing ``engine='local', engine_opts={'n_jobs' : -1}`` to ``init()``
* GuassianNB has been enabled in the interface by default.
* The ``AdaBoostClassifier`` has been disabled in the pipeline-interface by default. The ONNX converter for ``AdaBoost`` should not be used.
* The issue ``ValueError: Found unknown categories during transform`` has been fixed.
* You can manually specify a hyperparameter search space to AutoML. A new parameter was added to the pipeline. This allows you to freeze some hyperparameters or to expose further ones for tuning.
* New API: Refit an AutoML pipeline to another dataset. This is primarily used to handle updated training data, where you train the pipeline once, and refit in on newer data.
* AutoML no longer closes a user-specified Dask cluster.
* AutoML properly cleans up any existing futures on the Dask cluster at the end of fit.

MLX is upgraded to MLX v1.0.16 the changes include:

* MLX is now distributed in the General Machine Learning conda environments.
* Updated the explanation descriptions to use a base64 representation of the static plots. This obviates the need for creating a ``mlx_static`` directory.
* Replaced the boolean indexing in slicing Pandas dataFrame with integer indexing. After updating to ``Pandas >= 1.1.0`` the boolean indexing caused some issues. Integer indexing addresses these issues.
* Fixed MLX-related import warnings.
* Corrected an issue with ALE when the target values are strings.
* Removed the dependency on Paramiko.
* Addresses an issue with ALE when the target values are not of type ``list``.

August 11, 2020
---------------

* Support was added to use resource principles as an authentication mechanism for ADS.
* Support was added to MLX for an additional model explanation diagnostic, Accumulated Local Effects (ALEs).
* Support was added to MLX for "What-if" scenarios in model explainability.
* Improvements were made to the correlation heatmap calculations in ``show_in_notebook()``.
* Improvements were made to the model artifact.

The following bugs were fixed:

* Data Flow applications inherit the compartment assignment of the client. Runs inherit from applications by default. Compartment OCIDs can also be specified independently at the client, application, and run levels.
* The Data Flow log link for logs pulled from an application loaded into the notebook session is fixed.
* Progress bars now complete fully (in ``ADSModel.prepare()`` and ``prepare_generic_model()``).
* ``BaselineModel`` is now significantly faster and can be opted out of.

MLX upgraded to MLX v1.0.10 the changes include:

* Added support to specify the mlx_static root path (used for ALE summary).
* Added support for making mlx_static directory hidden (for example, <path>/.mlx_static/).
* Fixed issue with the boolean features in ALE.

June 9, 2020
------------

Numerous bug fixes including:

* Support for Data Flow applications and runs outside of a notebook session compartment. Support for specific object storage logs and script buckets at the application and run levels.
* ADS detects small shapes and gives warnings for AutoML execution.
* Removal of triggers in the Oracle Cloud Infrastructure Functions ``func.yaml`` file.
* ``DatasetFactory.open()`` incorrectly yielding a classification dataset for a continuous target was fixed.
* ``LabelEncoder`` producing the wrong results for category and object columns was fixed.
* An untrusted notebook issue when running model explanation visualizations were fixed.
* A warning about adaptive sampling requiring at least 1000 data points was added.
* A dtype cast float to integer into ``DatasetFactory.open("csv")`` was added.
* An option to specify the bucket of Data Flow logs when you create the application was added.

AutoML upgraded to 0.4.2 the changes include:

* Reduced parallelization on low compute hardware.
* Support for passing in a custom logger object in ``automl.init(logger=)``.
* Support for ``datetime`` columns. AutoML should automatically infer ``datetime`` columns based on the Pandas dataframe, and perform feature engineering on them. This can also be forced by using the ``col_types`` argument in ``pipeline.fit()``. The supported types are: ``['categorical', 'numerical', 'datetime']``

MLX upgraded to MLX 1.0.7 the changes include:

* Updated the feature distributions in the PDP/ICE plots (performance improvement).
* All distributions are now shown as PMFs. Categorical features show the category frequency and continuous features are computed using a NumPy histogram (with ‘auto’). They are also separate sub-plots, which are interactive.
* Classification PDP: The y-axis for continuous features is now auto-scaled (not fixed to 0-1).
* 1-feature PDP/ICE: The x-axis for continuous features now shows the entire feature distribution, whereas the plot may show a subset depending on the ``partial_range`` parameter (for example, ``partial_range=[0.2, 0.8]`` computes the PDP between the 20th and 80th percentile. The plot now shows the full distribution on the x-axis, but the line charts are only drawn between the specified percentile ranges).
* 2-feature PDP: The plot x and y axes are now auto-set to match the ``partial_range`` specified by the user. This ensures that the heatmap fills the entire plot by default. However, the entire feature distribution can be viewed by zooming out or clicking Autoscale in plotly.
* Support for plotting scatter plots using WebGL (``show_in_notebook(..., use_webgl=True)``) was added.
* The side issues that were causing the MLX Visualization Omitted warnings in JupyterLab were fixed.

April 30, 2020
--------------

* ADS integration with the `Oracle Cloud Infrastructure Data Flow <https://docs.cloud.oracle.com/en-us/iaas/data-flow/using/dfs_getting_started.htm>`__ service provides a more efficient and convenient to launch a Spark application and run Spark jobs
* ``show_in_notebook()`` has had "head" removed from accordion and is replaced with dataset "warnings".
* ``get_recommendations()`` is deprecated and replaced with ``suggest_recommendations()``, which returns a Pandas dataframe with all the recommendations and suggested code to implement each action.
* A progress indication of `Autonomous Data Warehouse <https://docs.cloud.oracle.com/en-us/iaas/Content/Database/Concepts/adboverview.htm>`__ reads has been added.

AutoML updated to version 0.4.1 from 0.3.1:

* More consistent handling of stratification and random state.
* Bug-fix for ``LightGBM`` and ``XGBoost`` crashing on AMD shapes was implemented.
* Unified Proxy Models across all stages of the AutoML Pipeline, ensuring leaderboard rankings are consistent was implemented.
* Remove visual option from the interface.
* The default tuning metric for both binary and multi-class classification has been changed to ``neg_log_loss``.
* Bug-fix in AutoML ``XGBoost``, where the predicted probabilities were sometimes NaN, was implemented.
* Fixed several corner case issues in Hyperparameter Optimization.

MLX updated to version 1.0.3 from 1.0.0:

* Added support for specifying the 'average' parameter in ``sklearn`` metrics by ``<metric>_<average>``, for examlple ``F1_avg``.
* Fixed an issue with the detailed scatter plot visualizations and cutoff feature/axis names.
* Fixed an issue with the balanced sampling in the Global Feature Permutation Importance explainer.
* Updated the supported scoring metrics in MLX. The ``PermutationImportance`` explainer now supports a large number of classification and regression metrics. Also, many of the metrics' names were changed.
* Updated LIME and ``PermutationImportance`` explainer descriptions.
* Fixed an issue where ``sklearn.pipeline`` wasn't imported.
* Fixed deprecated ``asscalar`` warnings.

March 18, 2020
--------------

.. admonition:: Access to ADW performance has been improved significantly

  Major improvements were made to the performance of the ADW ``dataset loader``. Your data is now loaded much faster, depending on your environment.


.. admonition:: Change to DatasetFactory.open() with ADW

  ``DatasetFactory.open()`` with ``format='sql'`` no longer requires the ``index_col`` to be specified. This was confusing, since "index" means something very different in databases. Additionally, the ``table`` parameter may now be either a table or a ``sql`` expression.

  .. code-block:: python3

    ds = DatasetFactory.open(
      connection_string,
      format = 'sql',
      table = """
        SELECT *
        FROM sh.times
        WHERE rownum <= 30
      """
    )

.. admonition:: No longer automatically starts an H2O cluster

  ADS no longer instantiates an H2O cluster on behalf of the user. Instead, you need to ``import h2o`` on your own and then start your own cluster.

.. admonition:: Profiling Dask APIs

  With support for Bokeh extension, you can now profile Dask operations and visualize profiler output. For more details, see `Dask ResourceProfiler <https://docs.dask.org/en/latest/diagnostics-local.html#resourceprofiler>`__.

  You can use the ``ads.common.analyzer.resource_analyze`` decorator to visualize the CPU and memory utilization of operations.

  During execution, it records the following information for each timestep:

  * Time in seconds since the epoch
  * Memory usage in MB
  * % CPU usage

  Example:

  .. code-block:: python3

    from ads.common.analyzer import resource_analyze
    from ads.dataset.dataset_browser import DatasetBrowser
    @resource_analyze
    def fetch_data():
        sklearn = DatasetBrowser.sklearn()
        wine_ds = sklearn.open('wine').set_target("target")
        return wine_ds
    fetch_data()

  The output shows two lines, one for the total CPU percentage used by all the workers, and one for total memory used.

.. admonition:: Dask Upgrade

  Dask is updated to version 2.10.1 with support for Oracle Cloud Infrastructure Object Storage. The 2.10.1 version provides better performance than the older version.
