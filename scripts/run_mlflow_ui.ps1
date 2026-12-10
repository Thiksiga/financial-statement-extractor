<#
 Open the MLflow UI on the classifier's tracking data.

 Usage:
   .\scripts\run_mlflow_ui.ps1                                   # sqlite:///mlflow.db in the repo root, port 5000
   .\scripts\run_mlflow_ui.ps1 -Store sqlite:///F:/mlflow/mlflow.db -Port 5001

 The service logs to the store named in CLASSIFIER_MLFLOW_TRACKING_URI; point -Store at the same one.
 Then open http://127.0.0.1:5000 and choose the experiment "template-classifier".
#>
param(
    [string]$Store = "sqlite:///mlflow.db",
    [int]$Port = 5000
)
Write-Host "MLflow UI on http://127.0.0.1:$Port  (store: $Store)"
python -m mlflow ui --backend-store-uri $Store --host 127.0.0.1 --port $Port
