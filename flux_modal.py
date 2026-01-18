import modal
import os

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    # Layer 1: Core ML Framework (Heaviest)
    .pip_install("torch")
    # Layer 2: Domain Libraries
    .pip_install("transformers", "accelerate", "huggingface_hub")
    # Layer 3: Web Infrastructure
    .pip_install("fastapi", "uvicorn", "pydantic[email]", "requests")
    # Layer 4: Specialized Components
    .pip_install("git+https://github.com/huggingface/diffusers.git")
)

app = modal.App("flux-klein-4b", image=image)

# Create a Volume to store the model weights persistence
# This prevents re-downloading/baking into the image every time
model_volume = modal.Volume.from_name("flux-klein-4b-vol", create_if_missing=True)
MODEL_DIR = "/model"

# Storage for generation jobs and results (TTL handled by cleanup cron)
results_dict = modal.Dict.from_name("flux-klein-jobs", create_if_missing=True)

# Shared state for throughput management
cache_dict = modal.Dict.from_name("flux-klein-cache", create_if_missing=True)
stats_dict = modal.Dict.from_name("flux-klein-stats", create_if_missing=True) # Rate limits, failure rates

@app.cls(
    gpu="A10G", 
    timeout=600, 
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": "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"})],
    max_containers=5,
    scaledown_window=240,
)
class FluxModel:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import Flux2KleinPipeline
        from huggingface_hub import snapshot_download
        
        # Check if model is populated in the volume
        # We look for a key file like 'model_index.json' to ensure it's there
        if not os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
            print("Model not found in volume. Downloading...")
            snapshot_download(
                "black-forest-labs/FLUX.2-klein-4B", 
                local_dir=MODEL_DIR,
                ignore_patterns=["*.msgpack", "*.bin"] # Optional optimization
            )
            # Commit the volume changes so they persist for other containers
            model_volume.commit()
            print("Model downloaded and volume committed.")
        else:
            print("Model found in volume.")

        # Optimization: Enable TF32 for faster inference on Ampere GPUs (A10G)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        self.device = "cuda"
        self.dtype = torch.bfloat16
        
        # Load the model from the Volume path
        self.pipe = Flux2KleinPipeline.from_pretrained(
            MODEL_DIR, 
            torch_dtype=self.dtype
        ).to(self.device) # Move entire model to GPU (Speed > VRAM savings since A10G has 24GB)

        # Optimize memory layout
        self.pipe.transformer.to(memory_format=torch.channels_last)
        self.pipe.vae.to(memory_format=torch.channels_last)

        # torch.compile can provide significant speedups but adds compilation time on first run
        # Uncomment below for max raw throughput if startup time isn't critical
        # self.pipe.transformer = torch.compile(self.pipe.transformer, mode="max-autotune", fullgraph=True)
        # self.pipe.vae.decode = torch.compile(self.pipe.vae.decode, mode="max-autotune", fullgraph=True)

    @modal.method()
    def generate(self, prompt: str, height: int = 1024, width: int = 1024, num_steps: int = 4, seed: int = 42) -> bytes:
        import io
        import torch
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        image = self.pipe(
            prompt=prompt,
            height=height,
            width=width,
            guidance_scale=1.0,
            num_inference_steps=num_steps,
            generator=generator
        ).images[0]
        
        # Convert to bytes
        byte_stream = io.BytesIO()
        image.save(byte_stream, format="PNG")
        return byte_stream.getvalue()

    @modal.method()
    def generate_job(self, job_id: str, request_data: dict, cache_key: str = None):
        import io
        import torch
        import time
        import requests
        
        payload = {"job_id": job_id, "status": "generating", "created_at": time.time()}
        results_dict[job_id] = payload
        
        start_time = time.time()
        try:
            # Generate Logic inline to avoid extra calls/overhead
            generator = torch.Generator(device=self.device).manual_seed(request_data["seed"])
            
            image = self.pipe(
                prompt=request_data["prompt"],
                height=request_data["height"],
                width=request_data["width"],
                guidance_scale=1.0,
                num_inference_steps=request_data["num_steps"],
                generator=generator
            ).images[0]
            
            duration = time.time() - start_time
            
            # Convert to hex for storage
            byte_stream = io.BytesIO()
            image.save(byte_stream, format="PNG")
            image_hex = byte_stream.getvalue().hex()
            
            final_payload = {
                "status": "completed", 
                "result": image_hex,
                "duration": duration,
                "completed_at": time.time()
            }
            results_dict[job_id] = final_payload
            
            # Cache the successful result
            if cache_key:
                cache_dict[cache_key] = job_id

            # Update success stats for circuit breaker
            fails = stats_dict.get("recent_fails", [])
            fails.append(0) # 0 = success
            stats_dict["recent_fails"] = fails[-CIRCUIT_BREAKER_WINDOW:]

            if request_data.get("webhook_url"):
                try: requests.post(request_data["webhook_url"], json={"job_id": job_id, "status": "completed"}, timeout=5)
                except: pass

        except Exception as e:
            logger.error(f"Job {job_id} failed: {str(e)}")
            results_dict[job_id] = {"status": "failed", "error": str(e), "failed_at": time.time()}
            
            # Update fail stats for circuit breaker
            fails = stats_dict.get("recent_fails", [])
            fails.append(1) # 1 = failure
            stats_dict["recent_fails"] = fails[-CIRCUIT_BREAKER_WINDOW:]

            if request_data.get("webhook_url"):
                try: requests.post(request_data["webhook_url"], json={"job_id": job_id, "status": "failed"}, timeout=5)
                except: pass

from fastapi import FastAPI, Response, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import logging
import time
import uuid
import hashlib
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

web_app = FastAPI()

# Configuration
RATE_LIMIT_PER_MINUTE = 60
MAX_QUEUE_DEPTH = 100
CIRCUIT_BREAKER_THRESHOLD = 0.5 # 50% failure rate
CIRCUIT_BREAKER_WINDOW = 10 # Last 10 jobs

def get_circuit_breaker_status():
    fails = stats_dict.get("recent_fails", [])
    if len(fails) < CIRCUIT_BREAKER_WINDOW: return False
    failure_rate = sum(fails) / len(fails)
    return failure_rate >= CIRCUIT_BREAKER_THRESHOLD

# Add CORS middleware
web_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Robustness Middleware (Rate Limiting, Circuit Breaker, Logging)
@web_app.middleware("http")
async def robustness_middleware(request: Request, call_next):
    start_time = time.time()
    
    # 1. Circuit Breaker Check
    if get_circuit_breaker_status() and request.url.path == "/generate":
        return Response(content='{"error": "Service in cooling down mode due to high failure rate"}', 
                        status_code=503, media_type="application/json")

    # 2. Basic Rate Limiting (by Client IP)
    client_ip = request.client.host
    now_min = int(time.time() / 60)
    rl_key = f"rl:{client_ip}:{now_min}"
    count = stats_dict.get(rl_key, 0)
    if count >= RATE_LIMIT_PER_MINUTE:
        return Response(content='{"error": "Rate limit exceeded"}', status_code=429, media_type="application/json")
    stats_dict[rl_key] = count + 1

    # Execute request
    response = await call_next(request)
    
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    logger.info(f"Path: {request.url.path} | Duration: {process_time:.4f}s")
    return response

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    height: Optional[int] = Field(1024, ge=256, le=1536)
    width: Optional[int] = Field(1024, ge=256, le=1536)
    num_steps: Optional[int] = Field(4, ge=1, le=20)
    seed: Optional[int] = Field(42, ge=0)
    webhook_url: Optional[str] = Field(None, description="Optional URL to POST result to")
    use_cache: Optional[bool] = Field(True, description="Whether to use cached results")



@app.function(schedule=modal.Period(hours=1))
def cleanup_flux_jobs():
    """Prune jobs older than 24 hours from the Dict."""
    now = time.time()
    pruned_count = 0
    # Modal Dict keys() is an iterator
    for job_id in list(results_dict.keys()):
        job = results_dict.get(job_id)
        # Check created_at or completed_at
        ts = job.get("created_at") or job.get("completed_at") or job.get("failed_at")
        if ts and (now - ts) > 86400: # 24 hours
            del results_dict[job_id]
            pruned_count += 1
    logger.info(f"Pruned {pruned_count} old jobs from results_dict.")

@web_app.get("/health")
async def health():
    return {"status": "healthy", "model": "flux.2-klein-4b"}

@web_app.post("/generate")
async def generate_image(request: GenerateRequest):
    # 1. Prompt Safety (Very basic)
    blocked_terms = ["nsfw", "violent", "gore"] 
    if any(term in request.prompt.lower() for term in blocked_terms):
        logger.warning(f"Blocked prompt: {request.prompt}")
        raise HTTPException(status_code=400, detail="Prompt contains blocked content")

    # 2. Cache Check
    # Create unique key from all generation params
    cache_payload = {k: v for k, v in request.dict().items() if k not in ["webhook_url", "use_cache"]}
    cache_key = hashlib.md5(json.dumps(cache_payload, sort_keys=True).encode()).hexdigest()
    
    if request.use_cache:
        cached_job_id = cache_dict.get(cache_key)
        if cached_job_id and cached_job_id in results_dict:
            logger.info(f"Cache hit for key {cache_key}")
            return {"job_id": cached_job_id, "status": "completed", "cached": True}

    # 3. Queue Depth Throttling
    # Approximate queue depth by counting 'generating' entries
    generating_count = sum(1 for j in results_dict.values() if isinstance(j, dict) and j.get("status") == "generating")
    if generating_count >= MAX_QUEUE_DEPTH:
        logger.warning(f"Queue full: {generating_count} jobs")
        raise HTTPException(status_code=503, detail="Server too busy, queue is full")

    job_id = str(uuid.uuid4())
    logger.info(f"Received request, job_id: {job_id}, cache_key: {cache_key}")
    
    # Trigger background generation
    # Trigger background generation
    FluxModel().generate_job.spawn(job_id, request.dict(), cache_key)
    
    return {"job_id": job_id, "status": "queued"}

@web_app.get("/result/{job_id}")
async def get_result(job_id: str):
    if job_id not in results_dict:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job_data = results_dict[job_id]
    
    if job_data["status"] == "completed":
        # Return the actual image if it's done
        image_bytes = bytes.fromhex(job_data["result"])
        return Response(content=image_bytes, media_type="image/png")
    
    return job_data

@app.function()
@modal.asgi_app()
def flux_fastapi_app():
    return web_app

@app.local_entrypoint()
def main():
    import time
    
    model = FluxModel()
    print("Starting 10-image benchmark...")
    
    prompts = [
        "A futuristic city in the style of cyberpunk",
        "A calm zen garden with cherry blossoms",
        "A portrait of a robot painted by Van Gogh",
        "A majestic lion with glowing eyes",
        "A spaceship landing on Mars",
        "A cozy cabin in the snowy woods",
        "An underwater coral reef with colorful fish",
        "A steampunk time machine",
        "A field of sunflowers under a starry night",
        "A dragon flying over a medieval castle"
    ]
    
    timings = []
    
    for i, prompt in enumerate(prompts):
        start_time = time.time()
        print(f"[{i+1}/10] Generating: '{prompt}'...")
        
        # Call remote function
        image_bytes = model.generate.remote(prompt)
        
        duration = time.time() - start_time
        timings.append(duration)
        print(f"[{i+1}/10] Finished in {duration:.2f}s")
        
        output_filename = f"flux-klein-{i+1}.png"
        with open(output_filename, "wb") as f:
            f.write(image_bytes)
            
    avg_time = sum(timings) / len(timings)
    print(f"\nBenchmark Complete!")
    print(f"Average time per image: {avg_time:.2f}s")
    print(f"Total time: {sum(timings):.2f}s")
