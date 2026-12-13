#!/usr/bin/env bash
# Usage: RELAY_NS=<namespace> relay.sh up|check|down
#
# Puts the proxy on this machine's 11434 behind a Service in a Kubernetes namespace, so pods call
# http://$RELAY_NAME.$RELAY_NS.svc.cluster.local:11434 like any base URL. Nothing listens on this
# machine's network: a chisel server pod, reached over `kubectl port-forward`, holds a reverse
# tunnel the chisel client here opens outward. `up` holds the tunnel and reopens it when either
# side drops, until Ctrl-C; `check` curls the Service from a pod; `down` deletes pod, Service and
# the Secret holding the tunnel password.
set -euo pipefail

ns=${RELAY_NS:?set RELAY_NS to the namespace}
name=${RELAY_NAME:-local-llm}
pod=$name-relay
port=11434
forward_port=18080
image=jpillora/chisel:1.10.1

password() { kubectl get secret "$pod" -n "$ns" -o jsonpath='{.data.AUTH}' | base64 -d; }

cleanup() {
  kill "${forward:-}" 2>/dev/null || true
  docker rm -f "$pod" >/dev/null 2>&1 || true
}

manifest() {
  # Clusters that admit no root container need a numeric uid; the image sets none.
  cat <<EOF
apiVersion: v1
kind: Pod
metadata: {name: $pod, labels: {app: $name}}
spec:
  securityContext: {runAsNonRoot: true, runAsUser: 1000, runAsGroup: 1000,
                    seccompProfile: {type: RuntimeDefault}}
  containers:
    - name: chisel
      image: $image
      args: ["server", "--port", "8080", "--reverse"]
      envFrom: [{secretRef: {name: $pod}}]
      ports: [{containerPort: 8080}, {containerPort: $port}]
      securityContext: {allowPrivilegeEscalation: false, capabilities: {drop: ["ALL"]}}
      resources: {requests: {cpu: 50m, memory: 64Mi}, limits: {cpu: "1", memory: 256Mi}}
---
apiVersion: v1
kind: Service
metadata: {name: $name}
spec:
  selector: {app: $name}
  ports: [{port: $port, targetPort: $port}]
EOF
}

up() {
  if ! kubectl get secret "$pod" -n "$ns" >/dev/null 2>&1; then
    # Chisel reads AUTH as `user:password`; random, and kept only in the Secret.
    printf 'AUTH=relay:%s\n' "$(openssl rand -hex 16)" |
      kubectl create secret generic "$pod" -n "$ns" --from-env-file=/dev/stdin >/dev/null
  fi
  manifest | kubectl apply -n "$ns" -f - >/dev/null
  kubectl wait pod/"$pod" -n "$ns" --for=condition=Ready --timeout=120s >/dev/null
  AUTH=$(password)
  export AUTH
  trap 'cleanup; exit 0' INT TERM
  while true; do
    kubectl port-forward -n "$ns" pod/"$pod" "$forward_port:8080" >/dev/null 2>&1 &
    forward=$!
    sleep 2
    # In Docker, host.docker.internal is this machine; AUTH travels by environment, not argument.
    # A bounded retry makes the client exit on a dead port-forward, so the loop reopens both.
    docker run --rm --name "$pod" -e AUTH "$image" client \
      --keepalive 25s --max-retry-count 5 --max-retry-interval 5s \
      "http://host.docker.internal:$forward_port" \
      "R:0.0.0.0:$port:host.docker.internal:$port" || true
    kill "$forward" 2>/dev/null || true
    wait "$forward" 2>/dev/null || true
    echo "$(date +%H:%M:%S) tunnel dropped; reopening" >&2
    sleep 3
  done
}

check() {
  # A curl from a pod is the only proof: the client can sit "Connected" on a dead tunnel.
  kubectl run "$name-check-$$" -n "$ns" --rm -i --restart=Never --image=curlimages/curl:8.11.1 \
    --overrides='{"spec":{"securityContext":{"runAsUser":100}}}' \
    --command -- curl -sS -m 10 "http://$name.$ns.svc.cluster.local:$port/health"
  echo
}

down() {
  cleanup
  kubectl delete -n "$ns" pod/"$pod" service/"$name" secret/"$pod" --ignore-not-found
}

case ${1:-} in
  up) up ;;
  check) check ;;
  down) down ;;
  *) echo "usage: RELAY_NS=<namespace> relay.sh up|check|down" >&2; exit 2 ;;
esac
