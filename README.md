# GPU Time-Slicing Test Guide: Native GKE vs Cast AI

This guide walks through setting up a Stable Diffusion workload on GKE to test GPU time-slicing capabilities, comparing native GKE features against Cast AI's GPU management.

## Overview

We'll deploy multiple Stable Diffusion pods sharing a single GPU through time-slicing, then generate automated load to test performance and cost efficiency.

**Test Architecture:**
- 1 GPU node (L4 or T4)
- 4 Stable Diffusion pods sharing the GPU
- Automated load generator creating random image requests
- Monitoring GPU utilization and performance

---

## Prerequisites

- GKE cluster running (1.23.7+ for time-slicing)
- `kubectl` configured
- `gcloud` CLI installed
- Python 3.8+ (for load generator)

---

## Part 1: Native GKE Setup

### Step 1: Create GPU Node Pool with Time-Slicing

```bash
# Set your variables
export CLUSTER_NAME="your-cluster-name"
export ZONE="us-central1-a"
export PROJECT_ID="your-project-id"

# Create node pool with L4 GPU and time-slicing enabled
gcloud container node-pools create gpu-timeslice-pool \
  --cluster=$CLUSTER_NAME \
  --project=$PROJECT_ID \
  --zone=$ZONE \
  --machine-type=g2-standard-4 \
  --accelerator=type=nvidia-l4,count=1,gpu-sharing-strategy=time-sharing,max-shared-clients-per-gpu=4 \
  --num-nodes=1 \
  --disk-size=100 \
  --disk-type=pd-standard

# Alternative: Use T4 GPU (cheaper option)
# gcloud container node-pools create gpu-timeslice-pool \
#   --cluster=$CLUSTER_NAME \
#   --project=$PROJECT_ID \
#   --zone=$ZONE \
#   --machine-type=n1-standard-4 \
#   --accelerator=type=nvidia-tesla-t4,count=1,gpu-sharing-strategy=time-sharing,max-shared-clients-per-gpu=4 \
#   --num-nodes=1 \
#   --disk-size=100 \
#   --disk-type=pd-standard
```

### Step 2: Verify GPU Driver Installation

```bash
# Check that GPU nodes are ready
kubectl get nodes -l cloud.google.com/gke-accelerator

# Verify NVIDIA device plugin is running
kubectl get pods -n kube-system | grep nvidia

# Check GPU sharing configuration
kubectl describe node <node-name> | grep -A 5 "Allocatable:"
# Should show nvidia.com/gpu: 4 (or your max-shared-clients value)
```

### Step 3: Create Namespace

```bash
kubectl create namespace gpu-test
```

### Step 4: Deploy Stable Diffusion with Time-Slicing

Save as `stable-diffusion-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: stable-diffusion
  namespace: gpu-test
spec:
  replicas: 4  # 4 pods sharing 1 physical GPU
  selector:
    matchLabels:
      app: stable-diffusion
  template:
    metadata:
      labels:
        app: stable-diffusion
    spec:
      containers:
      - name: sd-webui
        image: atinoda/text-generation-webui:default-nightly
        # Alternative stable image: absolutelyludicrous/automatic1111-webui:latest
        args: 
          - "--api"
          - "--listen" 
          - "--xformers"
          - "--no-half"
          - "--skip-torch-cuda-test"
        ports:
        - containerPort: 7860
          name: http
        resources:
          requests:
            nvidia.com/gpu: 1  # Each pod requests 1 "virtual" GPU
            memory: "8Gi"
            cpu: "2"
          limits:
            nvidia.com/gpu: 1
            memory: "8Gi"
            cpu: "2"
        env:
        - name: NVIDIA_VISIBLE_DEVICES
          value: "all"
        livenessProbe:
          httpGet:
            path: /
            port: 7860
          initialDelaySeconds: 300
          periodSeconds: 30
          timeoutSeconds: 10
        readinessProbe:
          httpGet:
            path: /
            port: 7860
          initialDelaySeconds: 300
          periodSeconds: 30
---
apiVersion: v1
kind: Service
metadata:
  name: stable-diffusion
  namespace: gpu-test
spec:
  type: LoadBalancer
  selector:
    app: stable-diffusion
  ports:
  - port: 80
    targetPort: 7860
    name: http
```

Deploy:

```bash
kubectl apply -f stable-diffusion-deployment.yaml

# Wait for pods to be ready (this takes 5-10 minutes as models download)
kubectl get pods -n gpu-test -w

# Check pod status
kubectl get pods -n gpu-test -o wide
```

### Step 5: Get Service Endpoint

```bash
# Get the LoadBalancer IP
kubectl get svc -n gpu-test stable-diffusion

# Wait for EXTERNAL-IP to be assigned
# Test access (replace <EXTERNAL-IP> with actual IP)
curl http://<EXTERNAL-IP>
```

### Step 6: Verify GPU Sharing

```bash
# Check GPU allocation on the node
kubectl describe node <node-name> | grep -A 10 "Allocated resources:"

# Should show 4/4 GPUs allocated (all 4 time-slices in use)

# Check individual pod GPU access
kubectl exec -n gpu-test <pod-name> -- nvidia-smi
```

---

## Part 2: Load Generator Setup

### Step 1: Install Python Dependencies

```bash
pip install requests
```

### Step 2: Create Load Generator Script

Save as `load_generator.py`:

```python
#!/usr/bin/env python3
"""
Stable Diffusion Load Generator
Sends random image generation requests to test GPU time-slicing
"""

import requests
import random
import time
import json
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

# Prompt templates
ANIMALS = ["cat", "dog", "elephant", "dragon", "unicorn", "panda", "fox", "owl", 
           "wolf", "bear", "tiger", "lion", "rabbit", "deer", "penguin"]
OBJECTS = ["umbrella", "sword", "book", "guitar", "telescope", "coffee cup", 
           "balloon", "hat", "camera", "laptop", "flower", "candle", "crown"]
EMOTIONS = ["happy", "sad", "angry", "surprised", "confused", "excited", 
            "peaceful", "curious", "determined", "playful", "sleepy"]
STYLES = ["watercolor", "oil painting", "digital art", "sketch", "photorealistic", 
          "anime", "pixel art", "cartoon", "impressionist", "cyberpunk", "fantasy art"]

class LoadGenerator:
    def __init__(self, api_url, concurrent_requests=4, delay_between_requests=2):
        self.api_url = api_url.rstrip('/')
        self.concurrent_requests = concurrent_requests
        self.delay_between_requests = delay_between_requests
        self.stats = {
            'total_requests': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0
        }
    
    def generate_prompt(self):
        """Generate random image prompt"""
        animal = random.choice(ANIMALS)
        obj = random.choice(OBJECTS)
        emotion = random.choice(EMOTIONS)
        style = random.choice(STYLES)
        return f"a {animal} holding a {obj} while {emotion} in {style} style"
    
    def generate_image(self, request_id):
        """Send image generation request to Stable Diffusion API"""
        prompt = self.generate_prompt()
        
        payload = {
            "prompt": prompt,
            "negative_prompt": "blurry, bad quality, distorted, deformed",
            "steps": 20,
            "cfg_scale": 7,
            "width": 512,
            "height": 512,
            "sampler_name": "Euler a"
        }
        
        start_time = time.time()
        try:
            response = requests.post(
                f'{self.api_url}/sdapi/v1/txt2img',
                json=payload,
                timeout=180
            )
            duration = time.time() - start_time
            
            if response.status_code == 200:
                self.stats['successful'] += 1
                self.stats['total_time'] += duration
                print(f"[{datetime.now().strftime('%H:%M:%S')}] ✓ Request {request_id}: {duration:.2f}s - {prompt}")
                return {'success': True, 'duration': duration, 'prompt': prompt}
            else: