import os
if os.environ.get('REVIEWED_RADIUS3_BOUNDED_INFERENCE') == '1':
    from inference_patch import install
    install()
    print('Radius-3 bounded inference enabled (training unchanged).', flush=True)
