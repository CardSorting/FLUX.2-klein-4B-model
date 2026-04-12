import modal
import os

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "huggingface_hub",
        "fastapi",
        "uvicorn",
        "pydantic[email]",
        "requests",
    )
    # Ensure fresh diffusers from git to get the new Flux2KleinKVPipeline class
    .run_commands("pip install -U git+https://github.com/huggingface/diffusers.git")
    # Verify the import works at image build time
    .run_commands("python3 -c 'from diffusers import Flux2KleinKVPipeline; print(\"Import success!\")'")
)

app = modal.App("flux-klein-9b-v2", image=image)

# Create a Volume to store the model weights persistence
# This prevents re-downloading/baking into the image every time
model_volume = modal.Volume.from_name("flux-klein-9b-kv-vol", create_if_missing=True)
MODEL_DIR = "/model"

# Storage for generation jobs and results
results_dict = modal.Dict.from_name("flux-klein-jobs", create_if_missing=True)

# Shared state for throughput management
cache_dict = modal.Dict.from_name("flux-klein-cache", create_if_missing=True)
stats_dict = modal.Dict.from_name("flux-klein-stats", create_if_missing=True) # Rate limits, failure rates

@app.cls(
    gpu="A100-40GB", 
    timeout=900, 
    volumes={MODEL_DIR: model_volume},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": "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"})],
    max_containers=5, 
    scaledown_window=240,
)
class FluxModel:
    @modal.enter()
    def load_model(self):
        import torch
        from diffusers import Flux2KleinKVPipeline, AutoPipelineForImage2Image
        from huggingface_hub import snapshot_download
        
        # Check if model is populated in the volume
        # We look for a key file like 'model_index.json' to ensure it's there
        if not os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
            print("Model (9B-KV) not found in volume. Downloading...")
            snapshot_download(
                "black-forest-labs/FLUX.2-klein-9b-kv", 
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
        from diffusers import Flux2KleinKVPipeline
        self.pipe = Flux2KleinKVPipeline.from_pretrained(
            MODEL_DIR, 
            torch_dtype=self.dtype
        ).to(self.device) # Move entire model to GPU (Speed > VRAM savings since A100 is 40GB+)

        # Optimize memory layout
        self.pipe.transformer.to(memory_format=torch.channels_last)
        self.pipe.vae.to(memory_format=torch.channels_last)

        # torch.compile can provide significant speedups but adds compilation time on first run
        # Uncomment below for max raw throughput if startup time isn't critical
        # self.pipe.transformer = torch.compile(self.pipe.transformer, mode="max-autotune", fullgraph=True)
        # self.pipe.vae.decode = torch.compile(self.pipe.vae.decode, mode="max-autotune", fullgraph=True)

        # No separate edit pipeline needed as Flux2KleinPipeline is unified
        pass



    @modal.method()
    def edit_job(self, job_id: str, request_data: dict, cache_key: str = None):
        import io
        import torch
        import time
        import requests
        import base64
        import inspect
        from PIL import Image
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        
        # Increment active jobs counter
        stats_dict.put("active_jobs", stats_dict.get("active_jobs", 0) + 1)
        
        res = {"job_id": job_id, "status": "generating", "created_at": time.time()}
        results_dict[job_id] = res
        
        start_time = time.time()
        try:
            # 1. Decode or fetch input image
            input_data = request_data["image"]
            
            if input_data.startswith(("http://", "https://")):
                logger.info(f"[Job {job_id}] Fetching image from URL: {input_data}")
                try:
                    # Robust retry strategy for URL fetching
                    session = requests.Session()
                    retries = Retry(total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504])
                    session.mount('https://', HTTPAdapter(max_retries=retries))
                    
                    resp = session.get(input_data, timeout=15)
                    resp.raise_for_status()
                    image_bytes = resp.content
                    logger.info(f"[Job {job_id}] Fetched bytes size: {len(image_bytes)}")
                except Exception as fetch_err:
                    raise ValueError(f"Failed to fetch image from URL after retries: {str(fetch_err)}")
            else:
                # Handle Base64
                b64_str = input_data
                logger.info(f"[Job {job_id}] Processing base64 image. Length: {len(b64_str)}. Head: {b64_str[:50]}...")

                if "," in b64_str:
                    b64_str = b64_str.split(",")[1]
                
                # Clean string and normalize padding
                b64_str = b64_str.strip().replace("\n", "").replace("\r", "")
                padding = len(b64_str) % 4
                if padding:
                    b64_str += "=" * (4 - padding)
                
                try:
                    image_bytes = base64.b64decode(b64_str)
                    logger.info(f"[Job {job_id}] Decoded bytes size: {len(image_bytes)}")
                except Exception as b64_err:
                    raise ValueError(f"Invalid base64 encoding: {str(b64_err)}")

            if not image_bytes:
                raise ValueError("Input image data results in empty bytes")

            # 2. Open and validate image header
            try:
                img_io = io.BytesIO(image_bytes)
                init_image = Image.open(img_io)
                init_image.load() # Force loading to catch identification errors early
                init_image = init_image.convert("RGB")
                logger.info(f"[Job {job_id}] Image identified: {init_image.format}, Size: {init_image.size}")
            except Exception as pil_err:
                hex_head = image_bytes[:16].hex()
                logger.error(f"[Job {job_id}] PIL failed to identify image. Header (hex): {hex_head}")
                raise ValueError(f"Cannot identify image file. Data may not be a valid image. Header: {hex_head}")

            init_image = init_image.resize((request_data["width"], request_data["height"]))

            generator = torch.Generator(device=self.device).manual_seed(request_data["seed"])
            
            # Signature-aware pipeline call
            # Map request_data keys to pipe parameters
            pipe_params = {
                "prompt": request_data["prompt"],
                "image": init_image,
                "num_inference_steps": request_data["num_steps"],
                "guidance_scale": request_data.get("guidance_scale", 3.5),
                "generator": generator,
                "width": request_data["width"],
                "height": request_data["height"]
            }
            
            # Filter parameters based on pipeline's __call__ signature
            sig = inspect.signature(self.pipe.__call__)
            filtered_params = {k: v for k, v in pipe_params.items() if k in sig.parameters}
            
            logger.info(f"[Job {job_id}] Calling pipe with params: {list(filtered_params.keys())}")
            
            # Use the unified pipe directly.
            image = self.pipe(**filtered_params).images[0]
            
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
            res = final_payload
            results_dict[job_id] = res
            
            # Cache the successful result
            if cache_key:
                cache_dict[cache_key] = job_id

            # Update success stats for circuit breaker (0 = success)
            fails = stats_dict.get("recent_fails", [])
            fails.append(0)
            stats_dict["recent_fails"] = fails[-CIRCUIT_BREAKER_WINDOW:]

            if request_data.get("webhook_url"):
                try: requests.post(request_data["webhook_url"], json={"job_id": job_id, "status": "completed"}, timeout=5)
                except: pass

        except Exception as e:
            is_client_error = isinstance(e, ValueError) or "400" in str(e)
            logger.error(f"Job {job_id} failed: {str(e)} (Client Error: {is_client_error})")
            res = {"status": "failed", "error": str(e), "failed_at": time.time()}
            results_dict[job_id] = res
            
            # Update fail stats ONLY for non-client errors (1 = internal failure)
            if not is_client_error:
                fails = stats_dict.get("recent_fails", [])
                fails.append(1)
                stats_dict["recent_fails"] = fails[-CIRCUIT_BREAKER_WINDOW:]

            if request_data.get("webhook_url"):
                try: requests.post(request_data["webhook_url"], json={"job_id": job_id, "status": "failed"}, timeout=5)
                except: pass
        finally:
            # Decrement active jobs counter
            stats_dict.put("active_jobs", max(0, stats_dict.get("active_jobs", 1) - 1))
            
            # Cleanup old results (keep last 100 if > 200)
            # v1.0.4: Final fix for modal.Dict len() using list(keys())
            all_keys = list(results_dict.keys())
            if len(all_keys) > 200:
                logger.info(f"Pruning old results... Current size: {len(all_keys)}")
                # Sort keys by created_at. Handled as a single fetch if possible? 
                # Modal Dict access is remote, so we'll be careful.
                items = []
                for k in all_keys:
                    v = results_dict.get(k)
                    if isinstance(v, dict):
                        items.append((k, v.get("created_at", 0)))
                    else:
                        items.append((k, 0))
                
                # Sort by created_at (ascending)
                items.sort(key=lambda x: x[1])
                
                # Delete the oldest 100
                for k, _ in items[:100]:
                    del results_dict[k]
                logger.info("Pruned 100 oldest results.")
            
            return res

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
RATE_LIMIT_PER_MINUTE = 120
MAX_QUEUE_DEPTH = 200
CIRCUIT_BREAKER_THRESHOLD = 0.8 # 80% failure rate
CIRCUIT_BREAKER_WINDOW = 20 # Last 20 jobs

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
    if get_circuit_breaker_status() and request.url.path == "/edit":
        return Response(content='{"error": "CIRCUIT_BREAKER", "detail": "Service in cooling down mode due to high failure rate"}', 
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



class EditRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=5000)
    image: str = Field(..., description="Base64 encoded string OR public URL of the input image")
    height: Optional[int] = Field(1024, ge=256, le=1536)
    width: Optional[int] = Field(1024, ge=256, le=1536)
    num_steps: Optional[int] = Field(4, ge=1, le=50)
    guidance_scale: Optional[float] = Field(3.5, ge=0.0, le=20.0)
    seed: Optional[int] = Field(42, ge=0)
    webhook_url: Optional[str] = Field(None, description="Optional URL to POST result to")
    use_cache: Optional[bool] = Field(True, description="Whether to use cached results")





@web_app.get("/health")
async def health():
    return {"status": "healthy", "model": "flux.2-klein-9b-kv", "version": "1.0.8-OBSERVABILITY"}



@web_app.post("/edit")
async def edit_image(request: EditRequest):
    # 1. Prompt Safety (Very basic)
    blocked_terms = ["nsfw", "violent", "gore"] 
    if any(term in request.prompt.lower() for term in blocked_terms):
        logger.warning(f"Blocked prompt: {request.prompt}")
        raise HTTPException(status_code=400, detail="Prompt contains blocked content")

    # 2. Cache Check (excluding large image string for key generation is tricky but typically we want exact match on image too)
    # We will include image in cache key as same prompt on different image = different result
    cache_payload = {k: v for k, v in request.dict().items() if k not in ["webhook_url", "use_cache"]}
    cache_key = hashlib.md5(json.dumps(cache_payload, sort_keys=True).encode()).hexdigest()
    
    if request.use_cache:
        cached_job_id = cache_dict.get(cache_key)
        if cached_job_id and cached_job_id in results_dict:
            logger.info(f"Cache hit for key {cache_key}")
            return {"job_id": cached_job_id, "status": "completed", "cached": True}

    # 3. Queue Analytics (Position & Wait Time)
    generating_count = stats_dict.get("active_jobs", 0)
    queue_pos = generating_count + 1
    # Estimate: ~5 seconds per inference step total across scaled containers
    # This is a heuristic: (pos * avg_time) / num_containers
    estimated_wait = max(5, queue_pos * 5) 

    job_id = str(uuid.uuid4())
    logger.info(f"Received edit request, job_id: {job_id} | queue_pos: {queue_pos}")
    
    # Trigger background editing
    FluxModel().edit_job.spawn(job_id, request.dict(), cache_key)
    
    return {
        "job_id": job_id, 
        "status": "queued", 
        "queue_position": queue_pos,
        "estimated_wait_time_seconds": estimated_wait
    }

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
    print("Flux Klein Edit Service (v2) Ready.")
    print("Run 'modal deploy flux_modal.py' to deploy.")
