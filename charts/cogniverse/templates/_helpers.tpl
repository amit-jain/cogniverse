{{/*
Expand the name of the chart.
*/}}
{{- define "cogniverse.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "cogniverse.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "cogniverse.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "cogniverse.labels" -}}
helm.sh/chart: {{ include "cogniverse.chart" . }}
{{ include "cogniverse.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | replace "+" "_" | trunc 63 | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- with .Values.commonLabels }}
{{ toYaml . }}
{{- end }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "cogniverse.selectorLabels" -}}
app.kubernetes.io/name: {{ include "cogniverse.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Component labels
*/}}
{{- define "cogniverse.componentLabels" -}}
app.kubernetes.io/component: {{ .component }}
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "cogniverse.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "cogniverse.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Return the proper image name
*/}}
{{- define "cogniverse.image" -}}
{{- $registryName := .imageRoot.registry -}}
{{- $repositoryName := .imageRoot.repository -}}
{{- $tag := .imageRoot.tag | toString -}}
{{- if .global }}
    {{- if .global.imageRegistry }}
     {{- $registryName = .global.imageRegistry -}}
    {{- end -}}
{{- end -}}
{{- if $registryName }}
{{- printf "%s/%s:%s" $registryName $repositoryName $tag -}}
{{- else }}
{{- printf "%s:%s" $repositoryName $tag -}}
{{- end -}}
{{- end -}}

{{/*
The small fixed image the chart runs curl from: the init Jobs and every
inference pod's startup gate. Pinned, so a release of any cogniverse image
never changes the pods that use it.
*/}}
{{- define "cogniverse.curlImage" -}}
curlimages/curl:8.14.1
{{- end -}}

{{/* The in-cluster vllm-llm-student Service's /v1 URL. */}}
{{- define "cogniverse.llmStudentServiceUrl" -}}
{{- printf "http://%s-vllm-llm-student:%d/v1" (include "cogniverse.fullname" .) (int .Values.inference.vllm_llm_student.service.port) -}}
{{- end -}}

{{/*
host:port/path an in-cluster URL resolves to, so every spelling of one
Service compares equal: case, a trailing slash, the scheme's default port,
and the release namespace's .<ns>, .<ns>.svc and .<ns>.svc.cluster.local
suffixes (with or without the root dot) are normalised away.
Call with (dict "url" $url "root" $).
*/}}
{{- define "cogniverse.clusterEndpointKey" -}}
{{- $url := .url | lower | trimSuffix "/" -}}
{{- $https := hasPrefix "https://" $url -}}
{{- $rest := $url | trimPrefix "https://" | trimPrefix "http://" -}}
{{- $parts := splitn "/" 2 $rest -}}
{{- $hostPort := splitList ":" $parts._0 -}}
{{- $host := index $hostPort 0 | trimSuffix "." -}}
{{- $port := ternary "443" "80" $https -}}
{{- if gt (len $hostPort) 1 -}}
{{- $port = index $hostPort 1 -}}
{{- end -}}
{{- $namespace := .root.Release.Namespace | lower -}}
{{- range list ".svc.cluster.local" ".svc" -}}
{{- $suffix := printf ".%s%s" $namespace . -}}
{{- if hasSuffix $suffix $host -}}
{{- $host = trimSuffix $suffix $host -}}
{{- end -}}
{{- end -}}
{{- $host = trimSuffix (printf ".%s" $namespace) $host -}}
{{- printf "%s:%s/%s" $host $port ($parts._1 | default "" | trimSuffix "/") -}}
{{- end -}}

{{/*
vLLM teacher LLM endpoint: the DSPy compile-time teacher and the backend
the semantic router serves pro-reasoning from. Resolves to the teacher's
``externalUrl`` when it has one; otherwise to the in-cluster vllm-llm-teacher
service, which ships at scale-to-zero (replicaCount: 0) until a device overlay
or an optimization_cli run scales it.
*/}}
{{- define "cogniverse.llmTeacherEndpoint" -}}
{{- $external := .Values.inference.vllm_llm_teacher.externalUrl -}}
{{- if $external -}}
{{- printf "%s/v1" $external -}}
{{- else -}}
{{- printf "http://%s-vllm-llm-teacher:%d/v1" (include "cogniverse.fullname" .) (int .Values.inference.vllm_llm_teacher.service.port) -}}
{{- end -}}
{{- end -}}

{{/*
litellm provider prefix the runtime emits for every model id. The
chart talks to all backends through the OpenAI-compatible wire
contract (vLLM, OpenAI proper, Modal, Anyscale,
Together…) so one prefix routes them all; the actual destination is
selected by ``api_base``. Centralised here so any future provider
swap is a one-line change.
*/}}
{{- define "cogniverse.llmProviderPrefix" -}}openai{{- end -}}

{{/*
Default api_key value for endpoints that don't require authentication
(in-cluster vLLM). litellm's openai-compatible client refuses
to dispatch with a null/empty key, so we hand it a sentinel string;
the receiving server ignores Authorization headers it doesn't check.
External SaaS providers should override via runtime.primaryLLM.apiKey
or by injecting the real secret into the runtime pod's environment.
*/}}
{{- define "cogniverse.llmPlaceholderApiKey" -}}placeholder-no-auth-needed{{- end -}}

{{/*
Secret holding the inference bearer, or empty when every enabled inference
service is in-cluster. The one place the Secret name and the
externalUrl test live; both the env source below and the spawned-workflow
wiring resolve the credential through it.
*/}}
{{- define "cogniverse.inferenceApiKeySecret" -}}
{{- $needsExternalKey := false -}}
{{- range $name, $cfg := .Values.inference -}}
{{- if $cfg.externalUrl -}}
{{- $needsExternalKey = true -}}
{{- end -}}
{{- end -}}
{{- if $needsExternalKey -}}cogniverse-inference-api-key{{- end -}}
{{- end -}}

{{/*
Runtime inference API key source. When any enabled inference service
is rendered with a non-empty externalUrl, the runtime and ingestor
consume the synced cogniverse-inference-api-key Secret. Fully in-cluster
renders keep the no-auth placeholder so local-only stacks do not need the
Secret at all.
*/}}
{{- define "cogniverse.inferenceApiKeyEnv" -}}
{{- $secret := include "cogniverse.inferenceApiKeySecret" . -}}
{{- if $secret -}}
valueFrom:
  secretKeyRef:
    name: {{ $secret }}
    key: COGNIVERSE_INFERENCE_API_KEY
    optional: false
{{- else -}}
value: {{ include "cogniverse.llmPlaceholderApiKey" . | quote }}
{{- end -}}
{{- end -}}

{{/*
Name of the shared optimization WorkflowTemplate. The runtime route, the
quality monitor and the annotation-feedback cron all submit Workflows that
reference it by this name, so it is resolved in one place.
*/}}
{{- define "cogniverse.optimizationWorkflowTemplateName" -}}
{{ include "cogniverse.fullname" . }}-optimization-runner
{{- end -}}

{{/* The mutex a run holds from bringing the on-demand teacher up until its restore. */}}
{{- define "cogniverse.teacherMutexName" -}}
optimization-teacher
{{- end -}}

{{/*
The deployments a teacher run stops for room, as a JSON list of
{deployment, replicas[, service]}: replicas is the chart's count to restore,
service the inference service key when the deployment is one. Entries that
are disabled, external or absent are skipped: nothing runs to pause. Fails
when an entry serves config.embeddingModel, which the run embeds text with.
*/}}
{{- define "cogniverse.teacherRunPauses" -}}
{{- $fullName := include "cogniverse.fullname" . -}}
{{- $out := list -}}
{{- range .Values.argo.optimization.teacherRun.pauses -}}
{{- if eq . "ingestor" -}}
{{- if $.Values.ingestor.enabled -}}
{{- $out = append $out (dict "deployment" (printf "%s-ingestor" $fullName) "replicas" (int $.Values.ingestor.replicaCount) "selector" (printf "app.kubernetes.io/instance=%s,app.kubernetes.io/component=ingestor" $.Release.Name)) -}}
{{- end -}}
{{- else -}}
{{- $cfg := (index $.Values.inference .) | default dict -}}
{{- if and $cfg.enabled (not $cfg.externalUrl) -}}
{{- if eq (toString $cfg.model) $.Values.config.embeddingModel -}}
{{- fail (printf "argo.optimization.teacherRun.pauses names %s, which serves config.embeddingModel=%s: an optimization run embeds text with it" . $.Values.config.embeddingModel) -}}
{{- end -}}
{{- $out = append $out (dict "deployment" (printf "%s-%s" $fullName (kebabcase .)) "replicas" (int $cfg.replicaCount) "service" . "selector" (printf "app.kubernetes.io/instance=%s,app.kubernetes.io/component=inference-%s" $.Release.Name .)) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- toJson $out -}}
{{- end -}}

{{/*
"true" when a GPU run renders: argo.optimization.gpuRun is enabled and the
gliclass router service, whose model cache the trainer reads, runs in the
cluster. cogniverse_cli.images builds the trainer image on the same condition.
*/}}
{{/*
The MinIO mirror of the open router corpus the __system__ router adapter
trains from: written by the open-corpus-mirror hook Job, read by the trainer.
*/}}
{{- define "cogniverse.openCorpusUri" -}}
s3://{{ .Values.minio.adapterBucket }}/open-router-corpus
{{- end -}}

{{- define "cogniverse.gpuRunEnabled" -}}
{{- $cfg := .Values.inference.gliclass | default dict -}}
{{- if and .Values.argo.optimization.gpuRun.enabled $cfg.enabled (not $cfg.externalUrl) -}}
true
{{- end -}}
{{- end -}}

{{/*
The step groups that make room for a serving lease: record the pause, then
stop the consumers (the ingestor) before the model services they call, each
group followed by a wait until its pods have exited.
*/}}
{{- define "cogniverse.makeRoomSteps" -}}
{{- $servers := list -}}
{{- $consumers := list -}}
{{- range (include "cogniverse.teacherRunPauses" . | fromJsonArray) -}}
{{- if .service -}}
{{- $servers = append $servers . -}}
{{- else -}}
{{- $consumers = append $consumers . -}}
{{- end -}}
{{- end -}}
- - name: record-pause
    template: serving-pause
    arguments:
      parameters:
      - name: mode
        value: pause-serving
{{- range (list $consumers $servers) }}
{{- if . }}
- {{- range . }}
  - name: stop-{{ .deployment }}
    template: scale-deployment
    arguments:
      parameters:
      - name: deployment
        value: {{ .deployment }}
      - name: replicas
        value: "0"
  {{- end }}
# A stopped pod holds its memory until it exits.
- {{- range . }}
  - name: gone-{{ .deployment }}
    template: wait-pods-gone
    arguments:
      parameters:
      - name: selector
        value: {{ .selector | quote }}
  {{- end }}
{{- end }}
{{- end }}
{{- end -}}

{{/*
The model-cache volume source of inference service ``.name``: the shared
host cache (hfCache.enabled), the service's PVC (hfCache.persistence), or
its node-local directory. Takes (dict "root" $ "name" <service key>).
*/}}
{{- define "cogniverse.modelCacheVolumeSource" -}}
{{- $root := .root -}}
{{- $persistence := ($root.Values.hfCache.persistence | default dict) -}}
{{- if $root.Values.hfCache.enabled -}}
hostPath:
  path: {{ $root.Values.hfCache.path }}
  type: Directory
{{- else if $persistence.enabled -}}
persistentVolumeClaim:
  claimName: {{ include "cogniverse.fullname" $root }}-{{ .name | kebabcase }}-model-cache
{{- else -}}
hostPath:
  path: /var/lib/cogniverse/hf-cache/{{ .name }}
  type: DirectoryOrCreate
{{- end -}}
{{- end -}}

{{/*
Modes whose training reads profile labels a label stage saved first
(optimization_cli STAGE_MODES["labels"]), and the mode whose golden set is
scored after its training (STAGE_MODES["eval"]).
*/}}
{{- define "cogniverse.profileLabelModes" -}}
["profile", "routing", "unified"]
{{- end -}}

{{- define "cogniverse.goldenEvalMode" -}}
triggered
{{- end -}}

{{/* The run-optimizer arguments, passed through from the workflow's own. */}}
{{- define "cogniverse.optimizerWorkflowArguments" -}}
{{- range list "mode" "tenant-id" "lookback-hours" "agents" "trigger-dataset" "options" }}
- name: {{ . }}
  value: "{{ printf "{{workflow.parameters.%s}}" . }}"
{{- end }}
{{- end -}}

{{/*
Env for a pod that submits optimization Workflows: the name of the shared
WorkflowTemplate the submitted Workflow references. That template owns the
container spec, the backend/inference/LLM env, the resource requests and
limits, the config mount and the per-tenant mutex.
*/}}
{{- define "cogniverse.optimizationWorkflowEnv" -}}
{{- if .Values.argo.enabled -}}
- name: OPTIMIZATION_WORKFLOW_TEMPLATE
  value: {{ include "cogniverse.optimizationWorkflowTemplateName" . }}
{{- end -}}
{{- end -}}

{{/*
Teacher LLM model id passed to litellm. ``inference.vllm_llm_teacher.model``
is the bare model name vLLM serves; the prefix is supplied by
``cogniverse.llmProviderPrefix``. config.json's teacher.model and the
pod's ``args[1]`` must reference the same bare model string —
vLLM's served-model-name defaults to whatever path is passed to
``vllm serve``.
*/}}
{{- define "cogniverse.teacherLLMModel" -}}
{{- printf "%s/%s" (include "cogniverse.llmProviderPrefix" .) .Values.inference.vllm_llm_teacher.model -}}
{{- end -}}

{{/* Same as ``cogniverse.teacherLLMModel`` WITHOUT the provider prefix: the
served model name an OAI-compatible endpoint expects. */}}
{{- define "cogniverse.teacherLLMModelBare" -}}
{{- .Values.inference.vllm_llm_teacher.model -}}
{{- end -}}

{{/* Set when the pro pod serves: enabled, and resident or at an externalUrl. */}}
{{- define "cogniverse.llmProServes" -}}
{{- $pro := .Values.inference.vllm_llm_pro -}}
{{- if or $pro.externalUrl (and $pro.enabled (not (include "cogniverse.inferenceOnDemand" $pro))) -}}
true
{{- end -}}
{{- end -}}

{{/* The pro pod's /v1 endpoint: its ``externalUrl`` when it has one, else its in-cluster Service. */}}
{{- define "cogniverse.llmProEndpoint" -}}
{{- $pro := .Values.inference.vllm_llm_pro -}}
{{- if $pro.externalUrl -}}
{{- printf "%s/v1" $pro.externalUrl -}}
{{- else -}}
{{- printf "http://%s-vllm-llm-pro:%d/v1" (include "cogniverse.fullname" .) (int $pro.service.port) -}}
{{- end -}}
{{- end -}}

{{/* The pro pod's model as ``dspy.LM`` takes it. */}}
{{- define "cogniverse.proLLMModel" -}}
{{- printf "%s/%s" (include "cogniverse.llmProviderPrefix" .) .Values.inference.vllm_llm_pro.model -}}
{{- end -}}

{{/*
Runtime primary LLM model, the id the runtime hands to ``dspy.LM`` verbatim:
``runtime.primaryLLM.model`` when set, else the student's model with
``cogniverse.llmProviderPrefix``.
*/}}
{{- define "cogniverse.primaryLLMModel" -}}
{{- if and .Values.runtime.primaryLLM .Values.runtime.primaryLLM.model -}}
{{- .Values.runtime.primaryLLM.model -}}
{{- else -}}
{{- printf "%s/%s" (include "cogniverse.llmProviderPrefix" .) .Values.inference.vllm_llm_student.model -}}
{{- end -}}
{{- end -}}

{{/*
``cogniverse.primaryLLMModel`` without the provider prefix, for callers that
post to ``/v1/chat/completions`` directly: vLLM matches the served model name
(``google/gemma-4-12B-it-qat-w4a16-ct``), not the litellm-routed form.
*/}}
{{- define "cogniverse.primaryLLMModelBare" -}}
{{- if and .Values.runtime.primaryLLM .Values.runtime.primaryLLM.model -}}
{{- .Values.runtime.primaryLLM.model -}}
{{- else -}}
{{- .Values.inference.vllm_llm_student.model -}}
{{- end -}}
{{- end -}}

{{/*
Runtime primary LLM api_base: ``runtime.primaryLLM.apiBase`` when the chat
model is served off-cluster, else the in-cluster vllm-llm-student Service.
An apiBase naming that Service, in any spelling
(cogniverse.clusterEndpointKey), needs inference.vllm_llm_student enabled.
*/}}
{{- define "cogniverse.primaryLLMEndpoint" -}}
{{- if and .Values.runtime.primaryLLM .Values.runtime.primaryLLM.apiBase -}}
{{- $apiBase := .Values.runtime.primaryLLM.apiBase -}}
{{- if not .Values.inference.vllm_llm_student.enabled -}}
{{- $apiBaseKey := include "cogniverse.clusterEndpointKey" (dict "url" $apiBase "root" .) -}}
{{- $studentKey := include "cogniverse.clusterEndpointKey" (dict "url" (include "cogniverse.llmStudentServiceUrl" .) "root" .) -}}
{{- if eq $apiBaseKey $studentKey -}}
{{- fail (printf "runtime.primaryLLM.apiBase=%s is the in-cluster vllm_llm_student Service: set inference.vllm_llm_student.enabled=true or point runtime.primaryLLM.apiBase at a served endpoint" $apiBase) -}}
{{- end -}}
{{- end -}}
{{- $apiBase -}}
{{- else if .Values.inference.vllm_llm_student.enabled -}}
{{- include "cogniverse.llmStudentServiceUrl" . -}}
{{- else -}}
{{- fail "inference.vllm_llm_student.enabled=false needs runtime.primaryLLM.apiBase: the chat model is served by the student pod or off-cluster" -}}
{{- end -}}
{{- end -}}

{{/*
Runtime service URL. All agents share the runtime pod, so the orchestrator
dispatches to them via path routing on this single URL
(e.g. http://<runtime>:8000/agents/<name>/process).
*/}}
{{- define "cogniverse.runtimeUrl" -}}
{{- printf "http://%s-runtime:%d" (include "cogniverse.fullname" .) (int .Values.runtime.service.port) -}}
{{- end -}}

{{/*
Vespa backend base URL (scheme + host, no port). Used by backend.url in
config.json so VespaBackend constructed from config (e.g. inside ingestion
worker tasks) reaches the in-cluster service rather than localhost.
*/}}
{{- define "cogniverse.vespaUrl" -}}
{{- printf "http://%s-vespa" (include "cogniverse.fullname" .) -}}
{{- end -}}

{{/*
Semantic-router entry URL — the Envoy data plane the runtime routes its
agent LLM calls through when ``semanticRouter.enabled``. The runtime reads
this from SEMANTIC_ROUTER_URL and rewrites each agent's api_base to it.
*/}}
{{- define "cogniverse.semanticRouterUrl" -}}
{{- printf "http://%s-semantic-router-envoy:%d/v1" (include "cogniverse.fullname" .) (int .Values.semanticRouter.envoy.service.port) -}}
{{- end -}}

{{/* host:port of an OpenAI-compatible endpoint URL, scheme and /v1 stripped.
The srEndpoint* helpers take the endpoint URL as their context. */}}
{{- define "cogniverse.srEndpointHostPort" -}}
{{- . | trimPrefix "http://" | trimPrefix "https://" | trimSuffix "/" | trimSuffix "/v1" | trimSuffix "/" -}}
{{- end -}}

{{- define "cogniverse.srEndpointHost" -}}
{{- index (include "cogniverse.srEndpointHostPort" . | splitList ":") 0 -}}
{{- end -}}

{{/* https when the endpoint is TLS, otherwise http. Envoy dials the backend
itself, so this decides both the default port and the transport it speaks. */}}
{{- define "cogniverse.srEndpointProtocol" -}}
{{- if hasPrefix "https://" . }}https{{ else }}http{{ end -}}
{{- end -}}

{{- define "cogniverse.srEndpointPort" -}}
{{- $hp := include "cogniverse.srEndpointHostPort" . | splitList ":" -}}
{{- if gt (len $hp) 1 -}}
{{- index $hp 1 -}}
{{- else if eq (include "cogniverse.srEndpointProtocol" .) "https" -}}
443
{{- else -}}
80
{{- end -}}
{{- end -}}

{{/* The student backend Envoy serves basic-chat from: the runtime's own LLM
endpoint. */}}
{{- define "cogniverse.srUpstreamHost" -}}
{{- include "cogniverse.srEndpointHost" (include "cogniverse.primaryLLMEndpoint" .) -}}
{{- end -}}

{{- define "cogniverse.srUpstreamPort" -}}
{{- include "cogniverse.srEndpointPort" (include "cogniverse.primaryLLMEndpoint" .) -}}
{{- end -}}

{{- define "cogniverse.srUpstreamProtocol" -}}
{{- include "cogniverse.srEndpointProtocol" (include "cogniverse.primaryLLMEndpoint" .) -}}
{{- end -}}

{{/* Set when the student serves pro decisions: no pro pod, and a teacher that is not serving or answers training only. */}}
{{- define "cogniverse.srTierDegraded" -}}
{{- $teacher := .Values.inference.vllm_llm_teacher -}}
{{- if and .Values.semanticRouter.enabled (not (include "cogniverse.llmProServes" .)) (or $teacher.trainingOnly (and (not $teacher.externalUrl) (or (not $teacher.enabled) (include "cogniverse.inferenceOnDemand" $teacher)))) -}}
pro_model_unavailable
{{- end -}}
{{- end -}}

{{/* Why the student stands in for a teacher that is meant to serve. A training-only teacher is not, so one serving model warns of nothing. */}}
{{- define "cogniverse.srTierWarning" -}}
{{- if and (include "cogniverse.srTierDegraded" .) (not .Values.inference.vllm_llm_teacher.trainingOnly) -}}
{{- if .Values.inference.vllm_llm_teacher.enabled -}}
WARNING: pro_model_unavailable: pro-reasoning uses the student because inference.vllm_llm_pro is not serving and inference.vllm_llm_teacher runs only during optimization (replicaCount=0) and inference.vllm_llm_teacher.externalUrl is empty.
{{- else -}}
WARNING: pro_model_unavailable: pro-reasoning uses the student because inference.vllm_llm_pro is not serving, inference.vllm_llm_teacher.enabled=false and inference.vllm_llm_teacher.externalUrl is empty.
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "cogniverse.srProCluster" -}}
{{- if include "cogniverse.srTierDegraded" . -}}
llm_upstream
{{- else -}}
llm_teacher
{{- end -}}
{{- end -}}

{{- define "cogniverse.srProEndpoint" -}}
{{- if include "cogniverse.llmProServes" . -}}
{{- include "cogniverse.llmProEndpoint" . -}}
{{- else if include "cogniverse.srTierDegraded" . -}}
{{- include "cogniverse.primaryLLMEndpoint" . -}}
{{- else -}}
{{- include "cogniverse.llmTeacherEndpoint" . -}}
{{- end -}}
{{- end -}}

{{- define "cogniverse.srProModelBare" -}}
{{- if include "cogniverse.llmProServes" . -}}
{{- .Values.inference.vllm_llm_pro.model -}}
{{- else if include "cogniverse.srTierDegraded" . -}}
{{- include "cogniverse.primaryLLMModelBare" . -}}
{{- else -}}
{{- include "cogniverse.teacherLLMModelBare" . -}}
{{- end -}}
{{- end -}}

{{/* The backend Envoy serves pro-reasoning from: the pro pod, else the teacher, else the student. */}}
{{- define "cogniverse.srTeacherHost" -}}
{{- include "cogniverse.srEndpointHost" (include "cogniverse.srProEndpoint" .) -}}
{{- end -}}

{{- define "cogniverse.srTeacherPort" -}}
{{- include "cogniverse.srEndpointPort" (include "cogniverse.srProEndpoint" .) -}}
{{- end -}}

{{- define "cogniverse.srTeacherProtocol" -}}
{{- include "cogniverse.srEndpointProtocol" (include "cogniverse.srProEndpoint" .) -}}
{{- end -}}

{{/*
Return the proper Docker Image Registry Secret Names
*/}}
{{- define "cogniverse.imagePullSecrets" -}}
{{- include "common.images.pullSecrets" (dict "images" (list .Values.image .Values.vespa.image .Values.phoenix.image) "global" .Values.global) -}}
{{- end -}}

{{/*
Compile all warnings into a single message.
*/}}
{{- define "cogniverse.validateValues" -}}
{{- $messages := list -}}
{{- $messages := append $messages (include "cogniverse.validateValues.ingress" .) -}}
{{- $messages := without $messages "" -}}
{{- $message := join "\n" $messages -}}

{{- if $message -}}
{{-   printf "\nVALUES VALIDATION:\n%s" $message -}}
{{- end -}}
{{- end -}}

{{/*
Validate ingress configuration
*/}}
{{- define "cogniverse.validateValues.ingress" -}}
{{- if and .Values.ingress.enabled (not .Values.ingress.className) -}}
cogniverse: ingress.className
    You must specify an ingress class name when ingress is enabled
{{- end -}}
{{- end -}}

{{/*
PyTorch TunableOp env for ROCm inference pods. On gfx1151 the default
hipBLASLt kernel heuristic mistunes many GEMM shapes; TunableOp benchmarks
candidates once per shape and reuses the winner. The results file lives in
the persistent model-cache mount (per-service name avoids collisions when
services share one hostPath cache; %d is the device id) so tuning survives
restarts and rollouts. Call with (dict "device" $device "name" $name "root" $).

Services on the pylate engine are excluded: their server faults the GPU
(exit 139) while TunableOp benchmarks an untuned GEMM shape, and real
traffic supplies a new shape on nearly every request. An individual
service overrides the engine-derived default with `tunableOp`.

`tunableOpTuning: false` keeps the tuned results in use but stops tuning
shapes the file does not hold; those run the default kernel instead of
stalling the request that first meets them.
*/}}
{{- define "cogniverse.tunableOpEnv" -}}
{{- $svc := (index .root.Values.inference .name) | default dict -}}
{{- $enabled := ne ($svc.engine | default "") "pylate" -}}
{{- if hasKey $svc "tunableOp" -}}{{- $enabled = $svc.tunableOp -}}{{- end -}}
{{- $tuning := true -}}
{{- if hasKey $svc "tunableOpTuning" -}}{{- $tuning = $svc.tunableOpTuning -}}{{- end -}}
{{- if and (eq .device "rocm") .root.Values.runtime.tunableOp $enabled }}
- name: PYTORCH_TUNABLEOP_ENABLED
  value: "1"
- name: PYTORCH_TUNABLEOP_TUNING
  value: {{ ternary "1" "0" $tuning | quote }}
- name: PYTORCH_TUNABLEOP_FILENAME
  value: /root/.cache/huggingface/tunableop_{{ .name | kebabcase }}_%d.csv
{{- end }}
{{- end -}}

{{/*
Model-server env that keeps the Hugging Face libraries off the network. The
model-warm init container has already put the pinned weights in the cache, so
the server loads from there; without this, vLLM asks the Hub for a repo file
listing on every start and fails to boot when DNS is down.
*/}}
{{- define "cogniverse.hubOfflineEnv" -}}
- name: HF_HUB_OFFLINE
  value: "1"
{{- end -}}

{{/*
The service root of a student served off-cluster: ``runtime.primaryLLM.apiBase``
without its ``/v1``, when no student pod runs. Empty otherwise.
*/}}
{{- define "cogniverse.studentExternalUrl" -}}
{{- if not .Values.inference.vllm_llm_student.enabled -}}
{{- include "cogniverse.primaryLLMEndpoint" . | trimSuffix "/" | trimSuffix "/v1" -}}
{{- end -}}
{{- end -}}

{{/*
INFERENCE_SERVICE_URLS JSON body — one {service_key: url} entry per enabled
inference service. A non-empty ``externalUrl`` (an absolute https URL, e.g. a
Modal endpoint service root) replaces the cluster-internal Service URL. The
student has none: off-cluster its entry is ``cogniverse.studentExternalUrl``.
*/}}
{{/*
An in-cluster inference service shipped at replicaCount 0 is on demand: it
runs only while a workflow scales it up, so nothing routes to it and it is
left out of the inference service URLs. So is a training-only teacher.
*/}}
{{- define "cogniverse.inferenceOnDemand" -}}
{{- if and .enabled (not .externalUrl) (hasKey . "replicaCount") (eq (int .replicaCount) 0) -}}
true
{{- end -}}
{{- end -}}

{{- define "cogniverse.inferenceServiceUrls" -}}
{{- $fullName := include "cogniverse.fullname" . -}}
{{- range $name, $cfg := .Values.inference -}}
{{- if and $cfg.externalUrl (eq $name "vllm_llm_student") -}}
{{- fail (printf "inference.%s.externalUrl is unsupported: the LLM endpoint is derived by runtime.primaryLLM instead" $name) -}}
{{- end -}}
{{- if $cfg.externalUrl -}}
{{- if or (hasSuffix "/v1" $cfg.externalUrl) (hasSuffix "/" $cfg.externalUrl) -}}
{{- fail (printf "inference.%s.externalUrl must be the service root URL (no trailing / or /v1)" $name) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{
{{- $first := true -}}
{{- with include "cogniverse.studentExternalUrl" . -}}
{{- $first = false }}
  "vllm_llm_student": "{{ . }}"
{{- end -}}
{{- range $name, $cfg := .Values.inference -}}
{{- if and (not $cfg.trainingOnly) (or (and $cfg.enabled (not (include "cogniverse.inferenceOnDemand" $cfg))) $cfg.externalUrl) }}
{{- if not $first }},{{ end -}}
{{- $first = false }}
  "{{ $name }}": "{{ if $cfg.externalUrl }}{{ $cfg.externalUrl }}{{ else }}http://{{ $fullName }}-{{ $name | kebabcase }}:{{ $cfg.service.port }}{{ end }}"
{{- end -}}
{{- end -}}
}
{{- end -}}

{{/*
Fails the render when config.defaultProfiles.video, .image, .audio, .document
or .code, or a config.defaultProfilesBeside entry of one of them, selects a
profile this composition cannot serve. Reads each profile from the rendered config.json:
it must be a profile of that type, and every inference_services key it binds
needs an enabled service or an externalUrl; the student needs neither when
runtime.primaryLLM.apiBase serves it. A beside list needs a default to
sit beside and does not repeat it. config.embeddingModel and, with
config.secondPass on, the second pass's profile need theirs too.
*/}}
{{- define "cogniverse.validateDefaultProfiles" -}}
{{- $selections := list -}}
{{- range $modality := list "video" "image" "audio" "document" "code" -}}
{{- $beside := index ($.Values.config.defaultProfilesBeside | default dict) $modality | default list -}}
{{- $name := index $.Values.config.defaultProfiles $modality -}}
{{- if $name -}}
{{- $selections = append $selections (dict "key" (printf "config.defaultProfiles.%s" $modality) "modality" $modality "name" $name) -}}
{{- range $other := $beside -}}
{{- if eq $other $name -}}
{{- fail (printf "config.defaultProfilesBeside.%s repeats config.defaultProfiles.%s=%s" $modality $modality $name) -}}
{{- end -}}
{{- $selections = append $selections (dict "key" (printf "config.defaultProfilesBeside.%s" $modality) "modality" $modality "name" $other) -}}
{{- end -}}
{{- else if $beside -}}
{{- fail (printf "config.defaultProfilesBeside.%s is set but config.defaultProfiles.%s selects no profile" $modality $modality) -}}
{{- end -}}
{{- end -}}
{{- $config := tpl (.Files.Get "files/config.json") . | fromJson -}}
{{- if .Values.config.secondPass -}}
{{- $name := $config.reranking.second_pass.profile -}}
{{- $selections = append $selections (dict "key" "config.secondPass=true with reranking.second_pass.profile" "modality" (index $config.backend.profiles $name).type "name" $name) -}}
{{- end -}}
{{- range $selection := $selections -}}
{{- $profile := index $config.backend.profiles $selection.name -}}
{{- if not $profile -}}
{{- fail (printf "%s=%s is not a profile in backend.profiles" $selection.key $selection.name) -}}
{{- end -}}
{{- if ne $profile.type $selection.modality -}}
{{- fail (printf "%s=%s is a profile of type %s" $selection.key $selection.name $profile.type) -}}
{{- end -}}
{{- range $role, $key := $profile.inference_services -}}
{{- if not (hasKey $.Values.inference $key) -}}
{{- fail (printf "%s=%s binds inference_services.%s to %s, which is not a service under inference" $selection.key $selection.name $role $key) -}}
{{- end -}}
{{- $svc := index $.Values.inference $key -}}
{{- $externalStudent := and (eq $key "vllm_llm_student") (include "cogniverse.studentExternalUrl" $) -}}
{{- if not (or $svc.enabled $svc.externalUrl $externalStudent) -}}
{{- fail (printf "%s=%s binds inference_services.%s to %s: set inference.%s.enabled=true or inference.%s.externalUrl" $selection.key $selection.name $role $key $key $key) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- $embedder := .Values.config.embeddingModel -}}
{{- $embedded := false -}}
{{- range $key, $svc := .Values.inference -}}
{{- if and (kindIs "map" $svc) (eq (toString $svc.model) $embedder) (or $svc.enabled $svc.externalUrl) -}}
{{- $embedded = true -}}
{{- end -}}
{{- end -}}
{{- if not $embedded -}}
{{- fail (printf "config.embeddingModel=%s is served by no enabled inference service or externalUrl" $embedder) -}}
{{- end -}}
{{- end -}}

{{/*
REDIS_URL for containers running cogniverse application code.

Defined once so a new deployment cannot pick up a stale copy of the auth
branch.
*/}}
{{- define "cogniverse.redisUrlEnv" -}}
{{- $fullName := include "cogniverse.fullname" . -}}
{{- if .Values.redis.enabled }}
{{- if .Values.redis.auth.enabled }}
- name: REDIS_PASSWORD
  valueFrom:
    secretKeyRef:
      name: {{ $fullName }}-redis-auth
      key: redis-password
- name: REDIS_URL
  value: "redis://:$(REDIS_PASSWORD)@{{ $fullName }}-redis:{{ .Values.redis.service.port }}/0"
{{- else }}
- name: REDIS_URL
  value: "redis://{{ $fullName }}-redis:{{ .Values.redis.service.port }}/0"
{{- end }}
{{- else }}
{{- fail "redis.enabled=false is unsupported: the runtime requires REDIS_URL, which the chart sets only from the in-cluster Redis" }}
{{- end }}
{{- end }}

{{/*
Public URL prefix the ingress publishes the runtime under.

The runtime is reached two ways: in-cluster on its Service, where the path
carries no prefix, and through the ingress, where every path starts with
this prefix. FastAPI strips a ``root_path`` that a request actually carries
and leaves every other path alone, so one value serves both. It is read
from the ingress rules rather than configured twice, and publishing the
runtime under two different prefixes has no single answer, so it fails.
*/}}
{{- define "cogniverse.apiPrefix" -}}
{{- $prefixes := list -}}
{{- if .Values.ingress.enabled -}}
{{- range .Values.ingress.hosts -}}
{{- range .paths -}}
{{- if eq .service "runtime" -}}
{{- $prefixes = append $prefixes (trimSuffix "/" .path) -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- $distinct := uniq $prefixes -}}
{{- if gt (len $distinct) 1 -}}
{{- fail (printf "runtime ingress paths must share one prefix, got %v" $distinct) -}}
{{- end -}}
{{- first $distinct | default "" -}}
{{- end -}}

{{/*
The runtime pod's termination grace period: uvicorn's graceful shutdown,
then the lifespan drains in turn (conversation saves 40 s, the A2A drain whose
cancelled work gets as long again, and background memory writes 30 s), plus
teardown. The two fixed drains are the runtime's own budgets.
*/}}
{{- define "cogniverse.runtime.terminationGracePeriodSeconds" -}}
{{- $a2a := mulf 2 (include "cogniverse.runtime.shutdown.a2aDrainSeconds" . | float64) -}}
{{- $uvicorn := include "cogniverse.runtime.shutdown.uvicornGracefulSeconds" . | float64 -}}
{{- $teardown := dig "shutdown" "teardownSeconds" 15 .Values.runtime -}}
{{- $total := addf $uvicorn 40 $a2a 30 $teardown -}}
{{- int (ceil $total) -}}
{{- end -}}

{{/*
runtime.shutdown budgets, defaulted when a release predating the block
reuses its values. uvicorn reads its graceful-shutdown timeout as an integer.
*/}}
{{- define "cogniverse.runtime.shutdown.uvicornGracefulSeconds" -}}
{{- $seconds := dig "shutdown" "uvicornGracefulSeconds" 15 .Values.runtime -}}
{{- if ne (float64 $seconds) (float64 (int $seconds)) -}}
{{- fail (printf "runtime.shutdown.uvicornGracefulSeconds must be a whole number of seconds (uvicorn reads it as an integer), got %v" $seconds) -}}
{{- end -}}
{{- int $seconds -}}
{{- end -}}

{{/*
The runtime's uvicorn worker-process count, one when a release predating
runtime.workers reuses its values.
*/}}
{{- define "cogniverse.runtime.workers" -}}
{{- $workers := dig "workers" 1 .Values.runtime -}}
{{- if or (ne (float64 $workers) (float64 (int $workers))) (lt (int $workers) 1) -}}
{{- fail (printf "runtime.workers must be a whole number of at least 1, got %v" $workers) -}}
{{- end -}}
{{- int $workers -}}
{{- end -}}

{{- define "cogniverse.runtime.shutdown.a2aDrainSeconds" -}}
{{- dig "shutdown" "a2aDrainSeconds" 30 .Values.runtime -}}
{{- end -}}

{{/*
Face-embed requests a client keeps in flight: the sidecar's CPU limit in whole
CPUs, at least 1. The sidecar runs one single-threaded inference per CPU, so
more requests than CPUs only queue against their own timeouts.
*/}}
{{- define "cogniverse.faceEmbedConcurrency" -}}
{{- $cpu := toString .Values.inference.face_embed.resources.limits.cpu -}}
{{- if hasSuffix "m" $cpu -}}
{{- max 1 (div (trimSuffix "m" $cpu | atoi) 1000) -}}
{{- else -}}
{{- max 1 (atoi $cpu) -}}
{{- end -}}
{{- end -}}

{{/*
Extra environment for the GPU runtime of one vLLM pod, from the service's
`gpuRuntimeEnv` map. Rendered ahead of the variables the chart sets, which
win on a shared name.
*/}}
{{- define "cogniverse.gpuRuntimeEnv" -}}
{{- range $key, $value := .gpuRuntimeEnv }}
- name: {{ $key }}
  value: {{ $value | toString | quote }}
{{- end }}
{{- end -}}
