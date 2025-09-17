# Synthetic Data Generation & Privacy Platform

Generate shareable **synthetic datasets** with **Laplace DP noise** and utility scoring.

## Endpoint
- `POST /generate` → returns synthetic records and `avg_knn_distance` utility proxy.

## Run
```bash
docker build -t synth-privacy .
docker run -p 9100:9100 synth-privacy
```
