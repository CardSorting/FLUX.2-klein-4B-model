try:
    from diffusers import Flux2KleinKVPipeline
    print("Flux2KleinKVPipeline is available!")
except ImportError:
    print("Flux2KleinKVPipeline NOT found.")
    try:
        from diffusers import FluxPipeline
        print("FluxPipeline is available.")
    except ImportError:
        print("FluxPipeline NOT found either.")
