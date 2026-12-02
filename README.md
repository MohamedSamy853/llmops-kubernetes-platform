# Kubernetes LLM Infrastructure

End-to-end LLM serving infrastructure on Kubernetes using **KServe**, **vLLM**, **KEDA**, **Prometheus**, **Grafana**, **NVIDIA GPU Operator**, **DCGM Exporter**, and **GuideLLM**.

This repository demonstrates how to deploy an LLM, expose an OpenAI-compatible inference endpoint, collect application / cluster / GPU metrics, visualize them in Grafana, and benchmark inference performance.

> **Demo model:** `Qwen/Qwen2.5-0.5B-Instruct`  
> **KServe InferenceService:** `qwen25-05b`  
> **Kubernetes namespace:** `llm-demo`

## Contents

- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Prerequisites](#prerequisites)
- [1. Install the local Kubernetes environment](#1-install-the-local-kubernetes-environment)
- [2. Install Helm](#2-install-helm)
- [3. Prepare the NVIDIA GPU environment](#3-prepare-the-nvidia-gpu-environment)
- [4. Install KServe](#4-install-kserve)
- [5. Install Prometheus and Grafana](#5-install-prometheus-and-grafana)
- [6. Configure the Hugging Face secret and model storage initializer](#6-configure-the-hugging-face-secret-and-model-storage-initializer)
- [7. Deploy the LLM](#7-deploy-the-llm)
- [8. Access the inference API and monitoring services](#8-access-the-inference-api-and-monitoring-services)
- [9. Import the Grafana dashboard](#9-import-the-grafana-dashboard)
- [10. Install GuideLLM and run benchmarks](#10-install-guidellm-and-run-benchmarks)
- [11. Metrics to observe](#11-metrics-to-observe)
- [Troubleshooting](#troubleshooting)
- [Cleanup](#cleanup)
- [References](#references)

## Architecture

The following diagram shows the main components and the flow of model deployment, inference, metrics collection, and benchmarking.

```mermaid
flowchart TB
    User[Client / Benchmark] -->|OpenAI-compatible HTTP| Ingress[KServe Predictor Service]
    Ingress --> VLLM[vLLM inference server]
    VLLM --> Model[Qwen 2.5 0.5B model]

    HF[Hugging Face Hub] -->|hf:// model URI| SI[KServe Storage Initializer]
    Secret[Hugging Face token Secret] --> SI
    SI -->|Downloads model before serving container starts| ModelVol[Shared model volume]
    ModelVol --> VLLM

    subgraph K8s[Kubernetes Cluster]
        subgraph Serving[LLM serving]
            Ingress
            VLLM
            SI
            ModelVol
        end
        KEDA[KEDA autoscaler] -->|Scaling signals| VLLM
        GPU[NVIDIA GPU Operator] --> DCGM[DCGM Exporter]
        VLLM -->|vLLM / Prometheus metrics| Prom[Prometheus]
        DCGM -->|GPU metrics| Prom
        Nodes[Node / container metrics] --> Prom
        Prom --> Grafana[Grafana dashboards]
    end

    Guide[GuideLLM] -->|Concurrent / synthetic workload| Ingress
    Grafana --> Viewer[Monitoring and analysis]
```

### High-level workflow

1. Kubernetes provides the cluster and schedules the serving workload.
2. KServe manages the `InferenceService` and its predictor deployment.
3. KServe's storage initializer downloads the model from Hugging Face using the `hf://` URI and a Kubernetes Secret containing the Hugging Face token.
4. vLLM loads the downloaded model and exposes an OpenAI-compatible API.
5. Prometheus scrapes vLLM, DCGM Exporter, and Kubernetes monitoring targets.
6. Grafana visualizes LLM, GPU, cluster, and autoscaling metrics.
7. KEDA provides event-driven autoscaling for the serving workload, according to the configured trigger and metric.
8. GuideLLM generates workloads and produces benchmark reports for performance analysis.

## Repository structure

```text
.
├── benchamark.sh
├── dashboard-for-performance-benchmark.mp4
├── grafana/
│   └── kserve_qwen_vllm_grafana_dashboard_v3.json
├── kubernetes_mainfest/
│   ├── hf-secret.yaml
│   ├── huggingface-storage.yaml
│   └── qwen25-05b-monitoring.yaml
└── results/
    ├── concurrency.csv
    ├── concurrency.html
    ├── concurrency.json
    ├── concurrency.png
    ├── ramp.csv
    ├── ramp.html
    ├── ramp.json
    ├── ramp.png
    ├── simple.csv
    ├── simple.html
    └── simple.json
```

> **Repository naming note:** The directory in the supplied tree is `kubernetes_mainfest` (with that spelling). The commands below use that exact directory name. If you rename it to `kubernetes_manifests`, update the commands accordingly. Also, the supplied deployment command refers to `qwen25-05b-kserve-monitoring.yaml`, while the supplied tree lists `qwen25-05b-monitoring.yaml`. Use the actual filename in your checkout; the examples below use `qwen25-05b-monitoring.yaml`.

The benchmark outputs are stored in [`results/`](results/). They include CSV, JSON, HTML, and (for the concurrency and ramp profiles) PNG reports. Open the HTML files in a browser for the detailed GuideLLM reports.

## Prerequisites

- Linux, macOS, or Windows with WSL2 (Ubuntu recommended for this walkthrough).
- Docker Engine / Docker Desktop with the Docker daemon running.
- `kubectl`.
- Helm 3.
- Minikube.
- An NVIDIA GPU supported by the installed NVIDIA driver and NVIDIA Container Toolkit / GPU Operator configuration.
- Python 3.10+ and `pip` for GuideLLM.
- A Hugging Face account and permission to download the selected model.
- Sufficient RAM, CPU, disk space, and GPU memory for the cluster and model.

The exact resource requirements depend on the model, serving configuration, and benchmark concurrency. A small model is used in this example; increase Minikube resources and GPU capacity for larger models or higher concurrency.

## 1. Install the local Kubernetes environment

### 1.1 Install Docker

Install and start Docker Desktop (Windows/macOS) or Docker Engine (Linux). On Windows, enable the WSL2 backend and ensure your Ubuntu distribution can access Docker.

Verify:

```bash
docker version
docker info
```

### 1.2 Install Minikube

Follow the official installation instructions for your operating system:

<https://minikube.sigs.k8s.io/docs/start/>

For Ubuntu / Debian, one installation option is:

```bash
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube
rm minikube-linux-amd64
```

Install `kubectl` using the official Kubernetes instructions:

<https://kubernetes.io/docs/tasks/tools/>

Verify:

```bash
minikube version
kubectl version --client
```

### 1.3 Start the cluster

Choose CPU, memory, and disk values that fit your machine. Example:

```bash
minikube start \
  --driver=docker \
  --cpus=8 \
  --memory=12288 \
  --disk-size=60g
```

If your environment has a supported GPU passthrough configuration, configure Minikube and the container runtime accordingly. GPU access from a Minikube Docker driver is environment-dependent; do not assume that a host GPU being visible in `nvidia-smi` automatically makes it available to Kubernetes pods.

Check the cluster:

```bash
kubectl get nodes
kubectl get pods -A
minikube status
```

For GPU workloads, verify the GPU from inside a Kubernetes pod after installing the NVIDIA components (see section 3).

## 2. Install Helm

Install Helm 3 using the official instructions:

<https://helm.sh/docs/intro/install/>

For Linux, the official installer script can be used:

```bash
curl https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
```

Verify:

```bash
helm version
```

Add and update the NVIDIA chart repository (used in the GPU Operator section):

```bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
```

## 3. Prepare the NVIDIA GPU environment

The NVIDIA GPU Operator manages the Kubernetes components required for GPU workloads, such as the driver (depending on configuration), device plugin, container toolkit, feature discovery, and DCGM-based monitoring components.

**Official NVIDIA installation guide:**  
<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html>

### 3.1 Install the GPU Operator

Review the NVIDIA guide and select the installation configuration appropriate for your host driver, operating system, Kubernetes distribution, and container runtime:

<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html>

Add the NVIDIA chart repository:

```bash
helm repo add nvidia https://helm.ngc.nvidia.com/nvidia
helm repo update
```

Install the chart (the version below is an example; use the version supported by your cluster and NVIDIA driver):

```bash
helm install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator \
  --create-namespace \
  --wait
```

This is a baseline installation, not a universal Minikube / WSL2 configuration. NVIDIA's default installation can deploy the driver, toolkit, device plugin, DCGM Exporter, and other GPU components. If your host already provides the driver and toolkit, NVIDIA documents configurations such as:

```bash
helm install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator \
  --create-namespace \
  --set driver.enabled=false \
  --set toolkit.enabled=false \
  --wait
```

Use that configuration only when it matches your actual host/runtime setup. For Minikube with Docker driver and WSL2 GPU passthrough, GPU access is environment-dependent; follow NVIDIA's prerequisites and Minikube GPU guidance rather than assuming that host `nvidia-smi` visibility automatically exposes a Kubernetes GPU resource. Do not install a second driver inside the cluster if the chosen setup requires using the host driver.

Check the operator and GPU components:

```bash
kubectl get pods -n gpu-operator
kubectl get nodes -o json | grep -A5 -B2 nvidia.com/gpu
kubectl describe node minikube
```

The node should advertise an allocatable `nvidia.com/gpu` resource when GPU discovery is configured correctly.

### 3.2 Validate GPU access from a pod

After the GPU Operator components are ready, test GPU visibility. The image and runtime configuration may need to be adjusted for your environment.

```bash
kubectl run nvidia-smi \
  --rm -it \
  --restart=Never \
  --image=nvidia/cuda:12.4.1-base-ubuntu22.04 \
  --limits='nvidia.com/gpu=1' \
  -- nvidia-smi
```

If the pod cannot be scheduled, inspect node capacity and GPU Operator pods:

```bash
kubectl describe pod nvidia-smi
kubectl get pods -n gpu-operator -o wide
kubectl describe node minikube
```

### 3.3 DCGM Exporter

DCGM Exporter exposes NVIDIA GPU telemetry in Prometheus format. Depending on the GPU Operator chart configuration/version, DCGM Exporter may be deployed and managed as part of the GPU Operator stack.

Check whether it is running:

```bash
kubectl get pods -A | grep -i dcgm
kubectl get daemonsets -A | grep -i dcgm
kubectl get services -A | grep -i dcgm
```

If it is not present, review the GPU Operator chart values for the installed version and enable its DCGM Exporter component using the supported configuration. Do not install a second independent exporter if the operator already manages one.

Useful GPU metrics include utilization, framebuffer memory, clocks, power, and temperature. The exact metric names depend on the DCGM Exporter version and metrics configuration.

## 4. Install KServe

Follow the official KServe quickstart. It documents the supported installation paths, prerequisites, and required components:

<https://kserve.github.io/website/docs/getting-started/quickstart-guide>

KServe supports different deployment modes. This project uses the **Standard** deployment mode, so install KServe in Standard mode and make sure the KServe version is compatible with the API versions and fields in the manifests in this repository.

### 4.1 Install KServe using its Helm-based installer

The KServe quickstart provides a helper script that installs KServe using Helm. Clone the KServe repository and check out the release you intend to use:

```bash
git clone https://github.com/kserve/kserve.git
cd kserve

# Example release shown in the current quickstart.
# Replace this with the version validated with this project's manifests.
git checkout v0.21.0
```

Install KServe in Standard mode:

```bash
./hack/kserve-install.sh \
  --kserve-version v0.21.0 \
  --type kserve \
  --standard
```

The helper script is KServe's supported Helm installation workflow; it handles the chart installation for the selected release. The quickstart currently documents Kubernetes 1.32+ for this release. Check the compatibility requirements before using a different KServe / Kubernetes version.

After installation:

```bash
kubectl get pods -A | grep -i kserve
kubectl get crd | grep -i serving
kubectl get deploy -A | grep -i kserve
```

If your deployment requires additional networking or ingress components, install and configure them according to the KServe quickstart and the selected deployment mode. Do not mix Serverless / Knative and Standard-mode instructions.

### 4.2 Create the project namespace

```bash
kubectl create namespace llm-demo
```

If the namespace already exists, Kubernetes will report that it already exists; that is safe to ignore.

Verify KServe resources:

```bash
kubectl get crd | grep -E 'inferenceservices|clusterstoragecontainers'
kubectl get pods -A | grep -i kserve
```

## 5. Install KEDA

KEDA provides event-driven autoscaling for Kubernetes workloads. In this project, the KServe serving workload is configured to scale based on the trigger and metric defined in the serving manifest.

Install KEDA using its official Helm chart:

```bash
helm repo add kedacore https://kedacore.github.io/charts
helm repo update

helm install keda kedacore/keda \
  --namespace keda \
  --create-namespace \
  --wait
```

Verify the KEDA components and CRDs:

```bash
kubectl get pods -n keda
kubectl get crd | grep keda
kubectl get scaledobjects -A
```

KEDA installation alone does not configure autoscaling for the model. The relevant `ScaledObject` / trigger configuration must also exist in the KServe manifest, and its metric source must be reachable. Confirm the configured metric, threshold, polling interval, cooldown period, and min/max replica settings before testing scale-out.

Official documentation: <https://keda.sh/docs/latest/deploy/>

## 5. Install Prometheus and Grafana

This project uses Prometheus for metrics collection and Grafana for dashboards. A common installation method is the `kube-prometheus-stack` Helm chart, which installs Prometheus, Grafana, Alertmanager, and Kubernetes monitoring components.

Add the Prometheus Community chart repository:

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
```

Create the monitoring namespace:

```bash
kubectl create namespace monitoring
```

Install the stack:

```bash
helm install monitoring prometheus-community/kube-prometheus-stack \
  --namespace monitoring \
  --wait
```

For repeatable deployments, pin a chart version and keep your values file under version control. If the stack is already installed in your cluster, do not install it a second time.

Check the pods and services:

```bash
kubectl get pods -n monitoring
kubectl get svc -n monitoring
```

The project dashboard expects Prometheus to scrape the relevant vLLM and DCGM Exporter metrics. Depending on the chart and project manifest versions, scraping may be configured through PodMonitor / ServiceMonitor resources, scrape annotations, or both. Verify the actual targets in Prometheus after deployment.

## 6. Configure the Hugging Face secret and model storage initializer

The model is fetched from Hugging Face using KServe's storage initializer. The initializer runs before the model-serving container starts, downloads the model into the shared model volume, and makes the files available to vLLM.

### 6.1 Create the Hugging Face token Secret

The repository includes:

```text
kubernetes_mainfest/hf-secret.yaml
```

The Secret must be created in the `llm-demo` namespace and contain a key named `HF_TOKEN`, because the storage initializer references that exact key.

**Recommended:** Create the Secret directly without committing the token to Git:

```bash
kubectl create namespace llm-demo --dry-run=client -o yaml | kubectl apply -f -

kubectl -n llm-demo create secret generic hf-secret \
  --from-literal=HF_TOKEN='<YOUR_HUGGING_FACE_TOKEN>' \
  --dry-run=client -o yaml | kubectl apply -f -
```

Replace the placeholder with your Hugging Face access token. Do not paste a real token into a public repository, README, screenshots, shell history, or commit history.

If you use the provided `hf-secret.yaml`, ensure it has the correct namespace, Secret name, and `HF_TOKEN` key. Prefer a template with a placeholder or use a secret manager / sealed secret workflow rather than committing a base64-encoded real token. Base64 is encoding, not encryption.

Verify the Secret exists without printing its value:

```bash
kubectl -n llm-demo get secret hf-secret
kubectl -n llm-demo describe secret hf-secret
```

### 6.2 Register the Hugging Face storage format with KServe

The repository includes:

```text
kubernetes_mainfest/huggingface-storage.yaml
```

The supplied `ClusterStorageContainer` configuration registers the `hf://` URI scheme and configures the storage initializer to read the Hugging Face token from the `hf-secret` Secret:

```yaml
apiVersion: serving.kserve.io/v1alpha1
kind: ClusterStorageContainer
metadata:
  name: hf-hub
spec:
  container:
    name: storage-initializer
    image: kserve/storage-initializer:latest
    env:
      - name: HF_TOKEN
        valueFrom:
          secretKeyRef:
            name: hf-secret
            key: HF_TOKEN
            optional: false
    resources:
      requests:
        memory: 2Gi
        cpu: "1"
      limits:
        memory: 4Gi
        cpu: "1"
  supportedUriFormats:
    - prefix: "hf://"
```

**Important configuration checks:**

- `ClusterStorageContainer` is a cluster-scoped resource in KServe versions that provide this CRD. Do not set `metadata.namespace` for a cluster-scoped resource.
- The Secret itself is namespaced. The storage initializer must be able to resolve the Secret in the namespace where the `InferenceService` is deployed. Confirm the behavior supported by your installed KServe version and the storage-container configuration.
- The Secret name and key must match exactly: `hf-secret` and `HF_TOKEN`.
- Use a storage-initializer image compatible with your installed KServe version. Pin a tested image tag or digest for reproducible deployments instead of relying on `latest`.

Apply the storage configuration:

```bash
kubectl apply -f huggingface-storage.yaml
kubectl get clusterstoragecontainers
kubectl describe clusterstoragecontainer hf-hub
```

If the CRD is not found, verify that the installed KServe release supports `ClusterStorageContainer` and that its CRD is installed:

```bash
kubectl get crd | grep -i clusterstorage
```

### 6.3 Model URI

The `InferenceService` should reference the Hugging Face model with the `hf://` URI format registered above. For this example:

```yaml
storageUri: hf://Qwen/Qwen2.5-0.5B-Instruct
```

The storage initializer downloads the model before the vLLM container starts. This is an initialization step, not a separate model registry service. Hugging Face Hub is the upstream model repository in this setup.

## 7. Deploy the LLM

Clone the repository:

```bash
git clone https://github.com/MohamedSamy853/llmops-kubernetes-platform.git
cd llmops-kubernetes-platform
```

Go to the Kubernetes manifests directory:

```bash
cd kubernetes_mainfest
```

Apply the Hugging Face Secret and storage initializer configuration if you have not already applied them:

```bash
kubectl apply -f hf-secret.yaml
kubectl apply -f huggingface-storage.yaml
```

> Ensure `hf-secret.yaml` does not contain a real token committed to the repository. If you created the Secret imperatively in section 6, you can skip applying the Secret manifest.

Apply the `InferenceService` manifest:

```bash
kubectl apply -f qwen25-05b-monitoring.yaml
```

If your actual file is named `qwen25-05b-kserve-monitoring.yaml`, use that filename instead.

Watch until the InferenceService becomes ready:

```bash
kubectl -n llm-demo get isvc qwen25-05b -w
```

Wait for `READY=True`, then press `Ctrl+C`.

Check the predictor pod:

```bash
kubectl -n llm-demo get pods \
  -l serving.kserve.io/inferenceservice=qwen25-05b

kubectl -n llm-demo describe isvc qwen25-05b
```

If it does not become ready, inspect the pod events and logs:

```bash
kubectl -n llm-demo get pods
kubectl -n llm-demo describe pod <POD_NAME>
kubectl -n llm-demo logs <POD_NAME> --all-containers=true
kubectl -n llm-demo get events --sort-by=.lastTimestamp
```

## 8. Access the inference API and monitoring services

Open three port-forwards in a terminal. These commands run in the background in Bash:

```bash
kubectl -n llm-demo port-forward svc/qwen25-05b-predictor 8080:80 >/dev/null 2>&1 &
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090 >/dev/null 2>&1 &
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80 >/dev/null 2>&1 &

sleep 3
```

If a service name differs in your installation, discover the actual service names:

```bash
kubectl -n llm-demo get svc
kubectl -n monitoring get svc
```

### 8.1 Test the model endpoint

The following request uses the OpenAI-compatible chat completions endpoint exposed by the vLLM server through KServe:

```bash
curl -s http://localhost:8080/openai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-0.5b-instruct",
    "messages": [
      {"role": "user", "content": "Say hi"}
    ],
    "max_tokens": 20
  }'
```

A successful response should contain a model completion in the JSON response.

### 8.2 Check Prometheus targets

Check active scrape targets and print the health of targets matching DCGM or the Qwen service:

```bash
curl -s 'http://localhost:9090/api/v1/targets?state=active' \
  | python3 -c "import sys,json; [print(t['labels'].get('job'), t['health']) for t in json.load(sys.stdin)['data']['activeTargets'] if 'dcgm' in str(t['labels']).lower() or 'qwen25' in str(t['labels']).lower()]"
```

The expected result is that the relevant targets show `up`. Target labels and job names can differ depending on the Prometheus configuration.

### 8.3 Query vLLM and GPU metrics

Check that Prometheus can return a vLLM metric:

```bash
curl -s 'http://localhost:9090/api/v1/query?query=vllm:num_requests_running'
```

Check a DCGM metric. The exact metric name depends on the exporter version and configuration; this is an example query used by this dashboard setup:

```bash
curl -s 'http://localhost:9090/api/v1/query?query=DCGM_FI_DEV_GPU_UTIL_RATIO'
```

If the query returns an empty vector, inspect the actual metric names exposed by your DCGM Exporter and use the matching name in the dashboard.

## 9. Import the Grafana dashboard

Retrieve the Grafana admin password:

```bash
kubectl -n monitoring get secret monitoring-grafana \
  -o jsonpath='{.data.admin-password}' | base64 -d
echo
```

Open Grafana:

<http://localhost:3000>

Log in with:

- **Username:** `admin`
- **Password:** the value returned by the command above

Import the dashboard:

1. Navigate to **Dashboards → New → Import**.
2. Upload `grafana/kserve_qwen_vllm_grafana_dashboard_v3.json`.
3. Select the Prometheus data source.
4. Click **Import**.
5. Set the time range to **Last 15 minutes** and refresh to **10 seconds** while benchmarking.

### Dashboard video

The following video demonstrates the Grafana dashboard and the metrics observed during the benchmark.

### Dashboard walkthrough

<video src="./dashboard-for-performance-benchmark.mp4" controls playsinline width="100%">
  Your browser does not support embedded videos.
  <a href="./dashboard-for-performance-benchmark.mp4">Watch the dashboard walkthrough (MP4)</a>.
</video>

[Open the dashboard video](./dashboard-for-performance-benchmark.mp4)

> **GitHub rendering note:** GitHub README rendering may not play a repository-relative MP4 inline in every view. If the video does not appear, keep the MP4 in the repository and use the link above, or upload it to a GitHub issue / discussion / release to obtain a GitHub-hosted asset URL and use that URL as the video source.

## 10. Install GuideLLM and run benchmarks

GuideLLM generates inference workloads and measures serving performance. The commands below use a Python virtual environment and a synthetic workload.

Refer to the official GuideLLM documentation for current installation options and CLI syntax:

<https://github.com/vllm-project/GuideLLM>

### 10.1 Create a Python environment

```bash
python3 -m venv ~/guidellm-venv
source ~/guidellm-venv/bin/activate

python -m pip install --upgrade pip
pip install "guidellm[recommended]"
```

Check the installation:

```bash
guidellm --help
```

From the repository root, create the results directory if it does not exist:

```bash
mkdir -p results
```

### 10.2 Run a simple concurrent benchmark

Make sure the KServe port-forward is running and the model endpoint responds before starting the benchmark.

```bash
guidellm run \
  --backend kind=openai_http,target=http://localhost:8080/openai,model=qwen2.5-0.5b-instruct,validate_backend=false \
  --tokenizer kind=huggingface_auto,model=Qwen/Qwen2.5-0.5B-Instruct \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128 \
  --profile kind=concurrent,streams=16 \
  --constraint kind=max_duration,seconds=120 \
  --output kind=json,path=results/simple.json \
  --output kind=csv,path=results/simple.csv \
  --output kind=html,path=results/simple.html
```

The benchmark configuration above uses:

- 256 synthetic prompt tokens.
- 128 generated output tokens.
- 16 concurrent streams.
- A maximum benchmark duration of 120 seconds.
- JSON, CSV, and HTML output formats.

### 10.3 Run the project benchmark script

The repository also includes `benchamark.sh` (matching the filename in the supplied project tree). Review the script before running it to understand its profiles, endpoint, duration, and output paths.

```bash
chmod +x benchamark.sh
./benchamark.sh
```

The repository's `results/` directory contains the saved benchmark outputs:

| Profile | Files |
|---|---|
| Simple | `simple.csv`, `simple.json`, `simple.html` |
| Concurrency | `concurrency.csv`, `concurrency.json`, `concurrency.html`, `concurrency.png` |
| Ramp | `ramp.csv`, `ramp.json`, `ramp.html`, `ramp.png` |

Open the HTML reports locally to inspect detailed benchmark results. The CSV and JSON files can be used for further analysis and plotting.

## 11. Metrics to observe

Keep the Grafana dashboard open while GuideLLM is running. Metrics should change as requests are sent to the model. Exact panel availability depends on the exporter, vLLM version, scrape configuration, and dashboard queries.

### LLM inference performance

- **Requests per second (RPS):** Request throughput.
- **Tokens per second:** Output generation throughput.
- **Time to First Token (TTFT):** Time from request submission until the first generated token.
- **Time Per Output Token (TPOT):** Average time between generated output tokens.
- **End-to-End Latency:** Total request completion time.

### vLLM internals

- **Prefill:** Processing the input prompt and building the initial KV cache.
- **Decode:** Autoregressive generation of output tokens.
- **KV Cache Usage:** Memory utilization for cached attention keys and values.
- **Prefix Cache Hit Rate:** How often reusable prompt prefixes are found in the prefix cache.

### GPU and cluster

- **GPU:** Utilization, VRAM / framebuffer memory, clock frequencies, and temperature from DCGM Exporter.
- **Kubernetes nodes / workloads:** CPU and memory utilization.
- **KEDA:** Scaled-object status, current metric values, desired replica count, and scaling activity.

### What to expect during a benchmark

With a concurrency profile of 16 streams, running requests should increase as GuideLLM sends requests. Tokens/sec, request throughput, and GPU utilization should respond to the load. TTFT and TPOT panels should begin to populate as requests complete.

vLLM commonly reserves or pre-allocates GPU memory for its KV cache, so VRAM usage may remain relatively stable during a benchmark. This is not necessarily a sign that inference is idle.

With a small model such as Qwen 2.5 0.5B, waiting requests may remain at zero under a modest workload. If the KEDA trigger is based on waiting requests, the configured scale-out threshold may therefore never be reached. To validate autoscaling, generate enough load to cross the configured threshold and verify the KEDA trigger, polling interval, cooldown period, minimum / maximum replicas, and metrics adapter configuration.

After a run, compare GuideLLM's latency and throughput results with the corresponding Grafana time window. Be careful to compare the same workload, time interval, and aggregation (for example, mean vs p95).

## Troubleshooting

### InferenceService is not ready

```bash
kubectl -n llm-demo get isvc
kubectl -n llm-demo get pods
kubectl -n llm-demo describe isvc qwen25-05b
kubectl -n llm-demo get events --sort-by=.lastTimestamp
```

Inspect the storage initializer and predictor container logs:

```bash
kubectl -n llm-demo logs <POD_NAME> -c storage-initializer
kubectl -n llm-demo logs <POD_NAME> -c kserve-container
```

Container names can differ; list them with `kubectl describe pod <POD_NAME>`.

### Hugging Face download fails

- Confirm the `hf-secret` Secret exists in the expected namespace.
- Confirm the key is exactly `HF_TOKEN`.
- Confirm the token is valid and has permission to download the model.
- Confirm the `hf://` URI is supported by the registered `ClusterStorageContainer`.
- Check storage initializer logs and available disk space.
- Confirm that the storage initializer image is compatible with the installed KServe release.

### vLLM metrics are missing

- Confirm the predictor pod is ready.
- Confirm the vLLM metrics endpoint is enabled and reachable.
- Check Prometheus targets and scrape configuration.
- Query the metric directly in Prometheus before troubleshooting the Grafana panel.
- Confirm that dashboard queries match the vLLM metric names exposed by your installed version.

### GPU panels are empty

- Confirm the GPU Operator and DCGM Exporter pods are running.
- Confirm the DCGM Exporter endpoint is exposed and scraped by Prometheus.
- Inspect the actual metric names exposed by the installed DCGM Exporter version.
- The dashboard in this repository is version 3; older dashboard versions may use different DCGM metric names.

### Grafana panels are empty

- Confirm Grafana is using the correct Prometheus data source.
- Set the time range to include the benchmark run.
- Check that Prometheus targets are `up`.
- Query the metric in Prometheus before troubleshooting the panel itself.

### KEDA does not scale out

- Check the `ScaledObject` and its events.
- Confirm the trigger metric is available and the threshold is reachable.
- Check the current / desired replica counts and KEDA operator logs.
- A benchmark may not create enough waiting requests to cross the configured threshold.

Useful commands:

```bash
kubectl get scaledobjects -A
kubectl describe scaledobject <SCALED_OBJECT_NAME> -n llm-demo
kubectl get hpa -n llm-demo
kubectl get pods -n keda
```

### GuideLLM cannot connect

- Confirm the KServe port-forward is active.
- Test the endpoint with `curl`.
- Confirm the backend URL includes `/openai` as configured.
- Confirm the model name matches the served model name.
- Check that the selected tokenizer can be downloaded and loaded.

## Cleanup

Stop the local port-forward processes:

```bash
pkill -f "kubectl.*port-forward"
```

Delete the model InferenceService:

```bash
kubectl delete -f qwen25-05b-monitoring.yaml -n llm-demo
```

Or delete it by name:

```bash
kubectl -n llm-demo delete isvc qwen25-05b
```

Delete project-specific storage configuration if no other service uses it:

```bash
kubectl delete clusterstoragecontainer hf-hub
```

Remove the monitoring stack if it was installed only for this project:

```bash
helm uninstall monitoring -n monitoring
```

Remove the GPU Operator only if no other workloads depend on it:

```bash
helm uninstall gpu-operator -n gpu-operator
```

Stop and delete the Minikube cluster when you no longer need it:

```bash
minikube stop
minikube delete
```

## References

- [KServe Quickstart Guide](https://kserve.github.io/website/docs/getting-started/quickstart-guide)
- [NVIDIA GPU Operator — Getting Started](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/getting-started.html)
- [Minikube — Getting Started](https://minikube.sigs.k8s.io/docs/start/)
- [Helm — Installation](https://helm.sh/docs/intro/install/)
- [Prometheus Community Helm Charts](https://github.com/prometheus-community/helm-charts)
- [KEDA — Helm installation](https://keda.sh/docs/latest/deploy/)
- [GuideLLM](https://github.com/vllm-project/GuideLLM)
- [Kubernetes Documentation](https://kubernetes.io/docs/home/)

---

## Project

**Repository:** <https://github.com/MohamedSamy853/llmops-kubernetes-platform>

Contributions, feedback, and suggestions are welcome.
