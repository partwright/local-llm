# Relay traps

- **The chisel client can sit "Connected" on a dead tunnel** while pods get ECONNREFUSED; only a
  curl from a pod (`relay.sh check`) proves the path. opencode does not retry ECONNREFUSED, so every
  client mid-turn dies with the tunnel.
- **Restart both ends.** A killed client leaves its reverse listener in the old pod ("Server cannot
  listen on R:11434"); delete the pod, then `up` again.
- **An expired kubectl login looks like a dead relay**: the probe pod never starts. GKE tokens ran
  out about 16 h after `gcloud auth login`.
- The pod URL is the `.svc.cluster.local` name; a server's DNS-rebinding guard refuses the bare
  Service name.
