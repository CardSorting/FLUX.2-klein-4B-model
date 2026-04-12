import modal
import base64
import time
import os

# Connect to the deployed model
try:
    Model = modal.Cls.from_name("flux-klein-9b-v2", "FluxModel")
except Exception as e:
    print(f"Error looking up model: {e}")
    exit(1)

# Create an instance
model = Model()

# Test Payload
payload = {
    "prompt": "a beautiful cinematic mountain landscape with purple aurora, 8k, highly detailed",
    "image": "https://images.unsplash.com/photo-1506744038136-46273834b3fb", 
    "width": 1024,
    "height": 1024,
    "num_steps": 4,
    "seed": 42
}

print("Submitting test job to flux-klein-9b (A100)...")
print("Note: This may take a few minutes if the model needs to be downloaded to the volume.")

start_time = time.time()
try:
    # Use a unique job ID for testing
    job_id = f"test-9b-{int(start_time)}"
    
    # The .remote() call triggers the job on Modal
    result = model.edit_job.remote(job_id, payload)
    print(f"DEBUG: result type: {type(result)}")
    print(f"DEBUG: result value: {result}")

    if result["status"] == "completed":
        image_bytes = bytes.fromhex(result["result"])
        output_path = "test_result_9b.png"
        with open(output_path, "wb") as f:
            f.write(image_bytes)
        
        duration = result.get("duration", time.time() - start_time)
        print(f"\n✨ Success! Output saved to: {output_path}")
        print(f"📈 Performance: {duration:.2f}s total (A100)")
        print(f"🔗 View Deployment: https://modal.com/apps/mariecoderinc/main/deployed/flux-klein-9b")
    else:
        print(f"\n❌ Job Failed!")
        print(f"Error: {result.get('error', 'Unknown Error')}")
        
except Exception as e:
    print(f"\n❌ Error during test execution: {e}")
