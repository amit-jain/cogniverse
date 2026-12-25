# Istio Service Mesh Guide

**Telemetry:** Integrated with Phoenix (no Jaeger needed)

**Service Naming:** This guide assumes Helm deployment with release name "cogniverse". Service names follow the pattern `cogniverse-<component>` (e.g., `cogniverse-runtime`, `cogniverse-phoenix`, `cogniverse-vespa`). If using a different release name, adjust service names accordingly.

The `charts/cogniverse/` chart ships no Istio resources; everything below is applied by the operator on top of a deployed chart. The commands and manifests target Istio 1.32.

---

## Overview

Istio provides production-grade service mesh capabilities for Cogniverse:

### Key Benefits

**Security**:

- Automatic mTLS between all services (zero code changes)
- Certificate rotation and management
- Fine-grained access control policies

**Resilience**:

- Automatic retries with exponential backoff
- Circuit breakers to prevent cascade failures
- Timeouts and connection pooling

**Traffic Control**:

- Canary deployments (send 10% traffic to new version)
- A/B testing (route by headers)
- Routing inside each cluster of a multi-cluster deployment

**Observability**:

- Distributed tracing via Phoenix (already deployed)
- Service topology visualization via Kiali
- Metrics collection via Prometheus and Grafana (installed separately)

---

## Prerequisites

### Local K3s Setup

```bash
# Install K3s (lightweight Kubernetes)
curl -sfL https://get.k3s.io | sh -

# Verify K3s is running
sudo k3s kubectl get nodes

# Create kubeconfig for kubectl
mkdir -p ~/.kube
sudo k3s kubectl config view --raw > ~/.kube/config
chmod 600 ~/.kube/config

# Verify kubectl access
kubectl get nodes
```

### Resource Requirements

**Minimal Profile** (recommended for home/development):

- **Services**: Istiod (control plane); the configuration below adds an ingress gateway

- **Requests**: 200m CPU and 768Mi memory for one replica of each, plus 50m CPU and 128Mi per sidecar

**Default Profile** (Istio's recommendation for production):

- **Services**: Istiod, ingress gateway; the [production configuration](#production-profile) adds an egress gateway and at least two replicas of each

- **Requests**: 2 CPU and 6Gi memory for two replicas each of istiod and the ingress gateway, plus the egress gateway and one sidecar per pod

Istio measures a sidecar at about 0.20 vCPU and 60 MB for 1,000 requests per second with 1 KB payloads and two worker threads ([Performance and Scalability](https://istio.io/latest/docs/ops/deployment/performance-and-scalability/)).

---

## Minimal Profile Installation (Recommended)

Istio's `minimal` profile installs only istiod; the configuration below adds an ingress gateway.

### Step 1: Install istioctl

```bash
# Download Istio 1.32
curl -L https://istio.io/downloadIstio | sh -
cd istio-1.32.*

# Add istioctl to PATH
export PATH=$PWD/bin:$PATH

# Verify installation
istioctl version
```

### Step 2: Install Istio with Minimal Profile + Phoenix Integration

Create Istio configuration with Phoenix tracing:

```yaml
# istio-config-minimal-phoenix.yaml
apiVersion: install.istio.io/v1alpha1
kind: IstioOperator
metadata:
  namespace: istio-system
  name: cogniverse-istio
spec:
  profile: minimal

  # Core mesh configuration
  meshConfig:
    # Enable access logging for debugging
    accessLogFile: /dev/stdout
    accessLogEncoding: JSON

    # Default tracing configuration (Phoenix OTLP)
    defaultConfig:
      tracing:
        sampling: 100.0  # 100% sampling for development (reduce for production)

    # Extension providers (Phoenix for tracing)
    extensionProviders:
    - name: phoenix-tracing
      opentelemetry:
        service: cogniverse-phoenix.default.svc.cluster.local
        port: 4317

  # Component configuration
  components:
    # Control plane (istiod)
    pilot:
      enabled: true
      k8s:
        resources:
          requests:
            cpu: 100m
            memory: 512Mi
          limits:
            cpu: 500m
            memory: 1Gi
        hpaSpec:
          minReplicas: 1
          maxReplicas: 2

    # Ingress gateway
    ingressGateways:
    - name: istio-ingressgateway
      enabled: true
      k8s:
        service:
          type: LoadBalancer
          ports:
          - name: http
            port: 80
            targetPort: 8080
          - name: https
            port: 443
            targetPort: 8443
        resources:
          requests:
            cpu: 100m
            memory: 256Mi
          limits:
            cpu: 500m
            memory: 512Mi
        hpaSpec:
          minReplicas: 1
          maxReplicas: 3

    # Egress gateway (disabled in minimal)
    egressGateways:
    - name: istio-egressgateway
      enabled: false

  # Values overrides
  values:
    global:
      # Proxy configuration (sidecar injected into each pod)
      proxy:
        resources:
          requests:
            cpu: 50m
            memory: 128Mi
          limits:
            cpu: 200m
            memory: 256Mi
```

Sidecars use mTLS with each other by default and still accept plaintext until [Step 7](#step-7-enable-mtls-strict-mode).

### Step 3: Deploy Istio

```bash
# Create istio-system namespace
kubectl create namespace istio-system

# Install Istio with minimal profile
istioctl install -f istio-config-minimal-phoenix.yaml -y

# Verify installation
kubectl get pods -n istio-system

# Expected output:
# NAME                                    READY   STATUS    RESTARTS   AGE
# istiod-xxxxxxxxx-xxxxx                  1/1     Running   0          2m
# istio-ingressgateway-xxxxxxxxx-xxxxx    1/1     Running   0          2m
```

### Step 4: Enable Sidecar Injection

Enable automatic sidecar injection for the `default` namespace (where Cogniverse services run):

```bash
# Label namespace for automatic sidecar injection
kubectl label namespace default istio-injection=enabled

# Verify label
kubectl get namespace -L istio-injection

# Expected output:
# NAME              STATUS   AGE   ISTIO-INJECTION
# default           Active   10d   enabled
# istio-system      Active   2m
```

### Step 5: Deploy Phoenix with OTLP Support (if not already deployed)

The `charts/cogniverse/templates/all-resources.yaml` Phoenix `Service` and `StatefulSet` expose both ports by default:

- `http` — `6006` (`.Values.phoenix.service.port`, Phoenix UI/API)
- `otlp-grpc` — `4317` (hardcoded container port, used for Istio tracing)

Istio reads a port's protocol from `appProtocol` or from a `<protocol>-` name prefix. `otlp-grpc` has neither, so set `appProtocol` for Envoy to send OTLP over HTTP/2.

**Option A: Deploy via Helm** (recommended):

```bash
# Install/upgrade Phoenix (OTLP port ships enabled by default)
helm upgrade --install cogniverse ./charts/cogniverse

# Verify Phoenix service has both ports
kubectl get svc cogniverse-phoenix -o yaml | grep -A 10 "ports:"

# Declare the OTLP port as gRPC
kubectl patch svc cogniverse-phoenix -p '{"spec":{"ports":[{"port":4317,"appProtocol":"grpc"}]}}'
```

**Option B: Manual deployment** (for testing only, without the Helm chart):

```bash
# Create standalone Phoenix deployment with OTLP support
kubectl apply -f - <<EOF
apiVersion: v1
kind: Service
metadata:
  name: phoenix
  namespace: default
spec:
  selector:
    app: phoenix
  ports:
  - name: http
    port: 6006
    targetPort: 6006
  - name: otlp-grpc
    port: 4317
    targetPort: 4317
    appProtocol: grpc
  type: ClusterIP
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: phoenix
  namespace: default
spec:
  replicas: 1
  selector:
    matchLabels:
      app: phoenix
  template:
    metadata:
      labels:
        app: phoenix
    spec:
      containers:
      - name: phoenix
        image: arizephoenix/phoenix:latest
        ports:
        - containerPort: 6006
          name: http
        - containerPort: 4317
          name: otlp-grpc
        env:
        - name: PHOENIX_WORKING_DIR
          value: /data
        - name: PHOENIX_GRPC_PORT
          value: "4317"
        volumeMounts:
        - name: phoenix-data
          mountPath: /data
        resources:
          requests:
            cpu: 100m
            memory: 512Mi
          limits:
            cpu: 500m
            memory: 1Gi
      volumes:
      - name: phoenix-data
        persistentVolumeClaim:
          claimName: phoenix-data
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: phoenix-data
  namespace: default
spec:
  accessModes:
  - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
EOF

# Verify Phoenix is running (manual deployment uses app=phoenix label)
kubectl get pods -l app=phoenix

# Check Phoenix logs
kubectl logs -l app=phoenix -f
```

**Note**: Manual deployment uses `app: phoenix` label, while Helm uses `app.kubernetes.io/component: phoenix`, and its Service is `phoenix`, so set the `phoenix-tracing` provider's `service` to `phoenix.default.svc.cluster.local`. The examples in this guide assume Helm deployment with release name "cogniverse".

### Step 6: Restart Services for Sidecar Injection

Restart existing Cogniverse services to inject Istio sidecars:

```bash
# Restart all deployments in default namespace
kubectl rollout restart deployment -n default

# If using StatefulSets, restart them too
kubectl rollout restart statefulset -n default

# Verify sidecars are injected (should show 2/2 READY)
kubectl get pods -n default

# Expected output (with Helm release name "cogniverse"):
# NAME                                    READY   STATUS    RESTARTS   AGE
# cogniverse-runtime-xxxxx-xxxxx          2/2     Running   0          1m
# cogniverse-web-xxxxx-xxxxx              2/2     Running   0          1m
# cogniverse-vespa-0                      2/2     Running   0          1m
# cogniverse-phoenix-0                    2/2     Running   0          1m
```

**Explanation of 2/2 READY:**

- Container 1: Application (runtime, web, etc.)

- Container 2: Envoy proxy sidecar (injected by Istio)

### Step 7: Enable mTLS (Strict Mode)

After verifying services work with sidecars, enable strict mTLS:

```bash
# Apply strict mTLS policy for all services in default namespace
kubectl apply -f - <<EOF
apiVersion: security.istio.io/v1
kind: PeerAuthentication
metadata:
  name: default-mtls-strict
  namespace: default
spec:
  mtls:
    mode: STRICT
EOF

# Verify mTLS is enabled
# Note: Use label selector matching your deployment method
# Helm deployment: app.kubernetes.io/component=runtime
# Manual deployment: app=runtime
istioctl proxy-config secret $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}')
```

### Step 8: Configure Tracing (Phoenix Integration)

Enable tracing for all services in the mesh:

```bash
# Apply Telemetry resource to enable tracing
kubectl apply -f - <<EOF
apiVersion: telemetry.istio.io/v1
kind: Telemetry
metadata:
  name: mesh-tracing
  namespace: istio-system
spec:
  tracing:
  - providers:
    - name: phoenix-tracing
    randomSamplingPercentage: 100.0  # 100% for dev, reduce to 1-10% for production
EOF

# Verify telemetry configuration
kubectl get telemetry -n istio-system
```

### Step 9: Verify Tracing Works

Test that traces are being sent to Phoenix via OTLP:

```bash
# Generate some traffic (note: use app.kubernetes.io/component label)
kubectl exec -it $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}') -c runtime -- curl -v http://localhost:8000/health

# Port-forward Phoenix UI
kubectl port-forward svc/cogniverse-phoenix 6006:6006

# Open browser to http://localhost:6006
# Navigate to "Traces" section
# You should see distributed traces from Istio service mesh
```

**What you'll see in Phoenix:**

- Service-to-service calls with timing

- HTTP method, URL and status code

- Trace spans showing Envoy proxy routing

---

## Observability Stack

### Kiali Dashboard (Service Mesh Visualization)

Kiali shows service mesh topology and health from the metrics Prometheus collects. The Istio addon manifests are for demonstration, not tuned for production:

```bash
# Install Prometheus and Kiali
kubectl apply -f https://raw.githubusercontent.com/istio/istio/release-1.32/samples/addons/prometheus.yaml
kubectl apply -f https://raw.githubusercontent.com/istio/istio/release-1.32/samples/addons/kiali.yaml

# Wait for Kiali to be ready
kubectl rollout status deployment/kiali -n istio-system

# Access Kiali dashboard
istioctl dashboard kiali

# Or port-forward manually
kubectl port-forward svc/kiali -n istio-system 20001:20001

# Open http://localhost:20001
```

**Kiali Features:**

- Service topology graph (visual map of all services)

- Traffic flow visualization (request rates, error rates)

- Configuration validation (detect misconfigurations)

- mTLS status indicators (see which services have mTLS enabled)

Kiali links to traces only in Jaeger or Grafana Tempo; view traces in Phoenix.

### Resource Monitoring

For minimal profile, use kubectl to monitor resources:

```bash
# Check resource usage
kubectl top pods -n istio-system
kubectl top pods -n default

# Check Istio proxy memory/CPU per pod (use correct label)
kubectl exec -it $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}') -c istio-proxy -- sh -c 'curl -s http://localhost:15000/stats/prometheus | grep -E "(memory|cpu)"'
```

---

## Multi-Cluster Routing by Tenant

An external load balancer picks the cluster from the tenant header, and Istio routes inside it.

This is a pattern operators configure themselves on top of the base deployment. The `X-Tenant-ID` decision happens at the external load balancer (NGINX/HAProxy/Cloud LB), before traffic reaches Istio; the Istio `Gateway` and `VirtualService` below then send it to the runtime, without reading `X-Tenant-ID`. Cogniverse's own in-cluster Envoy proxy (`charts/cogniverse/files/semantic-router/envoy.yaml`) is unrelated to this pattern — its `ext_proc` router picks the model each request goes to (the pro or the student upstream), identifying the caller by the `x-authz-user-id` header, not `X-Tenant-ID`.

### Architecture

```mermaid
flowchart TD
    LB["<span style='color:#000'><b>Load Balancer</b><br/>Tenant-aware routing<br/>Reads X-Tenant-ID header</span>"]
    US["<span style='color:#000'><b>Cluster US</b><br/>tenant_a<br/><br/>Istio VirtualService<br/>Routes internally</span>"]
    EU["<span style='color:#000'><b>Cluster EU</b><br/>tenant_b<br/><br/>Istio VirtualService<br/>Routes internally</span>"]

    LB -->|tenant_a| US
    LB -->|tenant_b| EU

    style LB fill:#b0bec5,stroke:#546e7a,color:#000
    style US fill:#90caf9,stroke:#1565c0,color:#000
    style EU fill:#90caf9,stroke:#1565c0,color:#000
```

**Key Points:**

- ✅ Load balancer routes based on `X-Tenant-ID` header

- ✅ Istio handles internal routing within cluster

- ✅ **Zero application code changes** needed

- ✅ Each cluster has separate Vespa, Phoenix, LLM instances

### Load Balancer Configuration

Configure your load balancer (NGINX, HAProxy, Cloud LB) to route by tenant:

**Example NGINX config:**
```nginx
# /etc/nginx/nginx.conf
upstream cluster_us {
    server us-cluster.example.com:443;
}

upstream cluster_eu {
    server eu-cluster.example.com:443;
}

map $http_x_tenant_id $backend {
    default         cluster_us;
    "tenant_a"      cluster_us;
    "tenant_b"      cluster_eu;
    "acme_corp"     cluster_us;
    "globex_inc"    cluster_eu;
}

server {
    listen 443 ssl;
    server_name api.cogniverse.com;
    ssl_certificate     /etc/nginx/tls/tls.crt;
    ssl_certificate_key /etc/nginx/tls/tls.key;

    location / {
        proxy_pass https://$backend;
        # SNI must match the Istio Gateway host
        proxy_ssl_server_name on;
        proxy_ssl_name $host;
        proxy_set_header X-Tenant-ID $http_x_tenant_id;
        proxy_set_header Host $host;
    }
}
```

**Example AWS ALB listener rule** (`aws elbv2 create-rule --cli-input-json`), with `cluster-us` as the listener's default action:
```json
{
  "ListenerArn": "<listener ARN>",
  "Priority": 10,
  "Conditions": [
    {
      "Field": "http-header",
      "HttpHeaderConfig": {
        "HttpHeaderName": "X-Tenant-ID",
        "Values": ["tenant_b", "globex_inc"]
      }
    }
  ],
  "Actions": [
    {
      "Type": "forward",
      "TargetGroupArn": "<cluster-eu target group ARN>"
    }
  ]
}
```

A target group belongs to the load balancer's Region. Register a cluster in another Region as `ip` targets reached over VPC peering ([target groups](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/load-balancer-target-groups.html)).

### Istio VirtualService (Per-Cluster Routing)

Within each cluster, the gateway sends every request to the runtime. The `cogniverse-tls-cert` secret must be in the ingress gateway's namespace, `istio-system`:

```yaml
# Apply this in each cluster
apiVersion: networking.istio.io/v1
kind: VirtualService
metadata:
  name: cogniverse-routing
  namespace: default
spec:
  hosts:
  - api.cogniverse.com
  gateways:
  - cogniverse-gateway
  http:
  - route:
    - destination:
        host: cogniverse-runtime
        port:
          number: 8000
---
apiVersion: networking.istio.io/v1
kind: Gateway
metadata:
  name: cogniverse-gateway
  namespace: default
spec:
  selector:
    istio: ingressgateway
  servers:
  - port:
      number: 443
      name: https
      protocol: HTTPS
    tls:
      mode: SIMPLE
      credentialName: cogniverse-tls-cert
    hosts:
    - api.cogniverse.com
```

### Testing Multi-Cluster Routing

```bash
# Test US cluster routing (tenant_a)
curl -X POST -H "X-Tenant-ID: tenant_a" -H "Content-Type: application/json" \
  -d '{"query": "test", "tenant_id": "tenant_a"}' https://api.cogniverse.com/search/

# Test EU cluster routing (tenant_b)
curl -X POST -H "X-Tenant-ID: tenant_b" -H "Content-Type: application/json" \
  -d '{"query": "test", "tenant_id": "tenant_b"}' https://api.cogniverse.com/search/

# Each cluster's Kiali graph should show only its own tenants' requests
```

---

## Traffic Control Examples

### Canary Deployment (Gradual Rollout)

The chart runs one runtime `Deployment` without a `version` label. Add `version: v1` to its pods and run the new version as a second `Deployment` behind the same Service with `version: v2`, then send it a small percentage of traffic:

```yaml
apiVersion: networking.istio.io/v1
kind: VirtualService
metadata:
  name: cogniverse-runtime-canary
  namespace: default
spec:
  hosts:
  - cogniverse-runtime
  http:
  - match:
    - headers:
        x-canary-user:
          exact: "true"
    route:
    - destination:
        host: cogniverse-runtime
        subset: v2-canary
      weight: 100

  - route:
    - destination:
        host: cogniverse-runtime
        subset: v1-stable
      weight: 95
    - destination:
        host: cogniverse-runtime
        subset: v2-canary
      weight: 5
---
apiVersion: networking.istio.io/v1
kind: DestinationRule
metadata:
  name: cogniverse-runtime
  namespace: default
spec:
  host: cogniverse-runtime
  subsets:
  - name: v1-stable
    labels:
      version: v1
  - name: v2-canary
    labels:
      version: v2
```

### Circuit Breaker (Prevent Cascade Failures)

Automatically stop sending traffic to unhealthy services:

```yaml
apiVersion: networking.istio.io/v1
kind: DestinationRule
metadata:
  name: vespa-circuit-breaker
  namespace: default
spec:
  host: cogniverse-vespa
  trafficPolicy:
    connectionPool:
      tcp:
        maxConnections: 100
      http:
        http1MaxPendingRequests: 50
        http2MaxRequests: 100
        maxRequestsPerConnection: 2
    outlierDetection:
      consecutive5xxErrors: 5
      interval: 30s
      baseEjectionTime: 30s
      maxEjectionPercent: 50
      minHealthPercent: 40
```

### Retry and Timeout Policies

Automatic retries with exponential backoff:

```yaml
apiVersion: networking.istio.io/v1
kind: VirtualService
metadata:
  name: vespa-resilience
  namespace: default
spec:
  hosts:
  - cogniverse-vespa
  http:
  - route:
    - destination:
        host: cogniverse-vespa
    timeout: 10s
    retries:
      attempts: 3
      perTryTimeout: 3s
      retryOn: 5xx,reset,connect-failure,refused-stream
```

---

## Production Profile

Istio has no `production` profile; this section extends `default`. Use it when you need:

- ✅ High availability (multi-replica control plane)
- ✅ Dedicated egress gateway
- ✅ Larger resource requests

### Production Profile Installation

```bash
# Install with Istio's default profile (recommended for production)
istioctl install --set profile=default -y

# Or use custom configuration
cat <<EOF | istioctl install -y -f -
apiVersion: install.istio.io/v1alpha1
kind: IstioOperator
metadata:
  namespace: istio-system
  name: cogniverse-istio-production
spec:
  profile: default  # Istio's "default" profile is recommended for production

  meshConfig:
    defaultConfig:
      tracing:
        sampling: 1.0  # 1% sampling for production
    extensionProviders:
    - name: phoenix-tracing
      opentelemetry:
        service: cogniverse-phoenix.default.svc.cluster.local
        port: 4317

  components:
    pilot:
      k8s:
        hpaSpec:
          minReplicas: 2
          maxReplicas: 5
        resources:
          requests:
            cpu: 500m
            memory: 2Gi
          limits:
            cpu: 2000m
            memory: 4Gi

    ingressGateways:
    - name: istio-ingressgateway
      enabled: true
      k8s:
        hpaSpec:
          minReplicas: 2
          maxReplicas: 5
        resources:
          requests:
            cpu: 500m
            memory: 1Gi
          limits:
            cpu: 2000m
            memory: 2Gi

    egressGateways:
    - name: istio-egressgateway
      enabled: true
      k8s:
        hpaSpec:
          minReplicas: 2
          maxReplicas: 5
EOF
```

### Production Monitoring (Prometheus + Grafana)

```bash
# Install Prometheus
kubectl apply -f https://raw.githubusercontent.com/istio/istio/release-1.32/samples/addons/prometheus.yaml

# Install Grafana with Istio dashboards
kubectl apply -f https://raw.githubusercontent.com/istio/istio/release-1.32/samples/addons/grafana.yaml

# Access Grafana
istioctl dashboard grafana

# Pre-built dashboards available:
# - Istio Mesh Dashboard (overall mesh health)
# - Istio Service Dashboard (per-service metrics)
# - Istio Workload Dashboard (per-pod metrics)
# - Istio Performance Dashboard (Istio's own resource usage)
```

---

## Troubleshooting

### Sidecar Not Injected

```bash
# Check namespace label
kubectl get namespace default -L istio-injection

# If missing, add label
kubectl label namespace default istio-injection=enabled

# Restart deployment to inject sidecar
kubectl rollout restart deployment/cogniverse-runtime
```

### mTLS Connection Errors

```bash
# Check mTLS status for a pod (use correct label)
istioctl proxy-config secret $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}')

# Check peer authentication policy
kubectl get peerauthentication -n default

# View Envoy proxy logs (use correct label)
kubectl logs -l app.kubernetes.io/component=runtime -c istio-proxy
```

### Tracing Not Appearing in Phoenix

```bash
# Check Telemetry resource
kubectl get telemetry -n istio-system

# Check Phoenix is receiving traces (note: manual deployment uses app=phoenix)
kubectl logs -l app.kubernetes.io/component=phoenix | grep -i otlp

# Verify Envoy is sending traces (use correct labels)
kubectl exec -it $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}') -c istio-proxy -- curl -s http://localhost:15000/config_dump | grep tracing

# Test manual trace generation
kubectl exec -it $(kubectl get pod -l app.kubernetes.io/component=runtime -o jsonpath='{.items[0].metadata.name}') -c runtime -- curl -v http://localhost:8000/health
```

### High Resource Usage

```bash
# Check Istio component resource usage
kubectl top pods -n istio-system

# Check per-pod sidecar usage
kubectl top pods -n default --containers | grep istio-proxy

# Reduce sidecar resources if needed
# (the annotations are read from the pod template)
kubectl patch deployment cogniverse-runtime -p '{"spec":{"template":{"metadata":{"annotations":{"sidecar.istio.io/proxyCPU":"50m","sidecar.istio.io/proxyMemory":"128Mi"}}}}}'
```

### Gateway Not Accessible

```bash
# Check gateway status
kubectl get gateway -n default
kubectl get virtualservice -n default

# Check ingress gateway service
kubectl get svc istio-ingressgateway -n istio-system

# Get external IP
kubectl get svc istio-ingressgateway -n istio-system -o jsonpath='{.status.loadBalancer.ingress[0].ip}'

# For K3s with Traefik, you might need to use NodePort or port-forward
kubectl port-forward -n istio-system svc/istio-ingressgateway 8080:80
```

---

## Summary

**Minimal Profile** (recommended for home/development):

- ✅ Core service mesh features (mTLS, retries, circuit breakers)

- ✅ Phoenix integration (no Jaeger needed)

- ✅ Kiali for visualization

- ✅ One replica of each component until load scales it

**Production Profile** (enterprise scale):

- ✅ All minimal features

- ✅ High availability (multi-replica)

- ✅ Egress gateway

- ✅ Prometheus + Grafana, installed separately

**Key Takeaways:**

1. **Phoenix replaces Jaeger** - single telemetry stack

2. **Multi-cluster routing by tenant** - decided at the load balancer, no code changes

3. **Automatic mTLS** - secure by default

4. **Traffic control** - canary, A/B testing, circuit breakers

5. **Kiali visualization** - see your mesh in real-time

---

## Related Documentation

- [Deployment Guide](deployment.md) - Overall deployment strategy
- [Kubernetes Deployment](kubernetes-deployment.md) - K8s setup without Istio
- [Configuration](configuration.md) - Multi-tenant configuration
- [Performance & Monitoring](performance-monitoring.md) - Performance tuning
