import traceback
from faster_whisper import WhisperModel

# Use the larger v3 model which is more accurate for multilingual transcription
model_name = 'large-v3'
for compute in ('int8','float32'):
    try:
        print(f'Attempting to load model {model_name} with compute_type={compute} (this will download weights if needed)')
        m = WhisperModel(model_name, device='cpu', compute_type=compute)
        print('Loaded successfully with compute_type=', compute)
        try:
            if hasattr(m,'close'):
                m.close()
        except Exception:
            pass
        break
    except Exception as e:
        print('Failed with compute_type=', compute, 'error:')
        traceback.print_exc()
else:
    print('All attempts to load model failed')
