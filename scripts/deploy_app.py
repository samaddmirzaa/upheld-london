"""Send the app to its Hugging Face Space
"""
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).parents[1]
SPACE = 'samaddmirzaa/upheld'

# The first lines of the Space's README are its settings
README = f"""---
title: Upheld
short_description: Has your landlord missed a legal deadline?
sdk: gradio
sdk_version: {version('gradio')}
python_version: 3.12.12
app_file: app.py
models: [samaddmirzaa/upheld-story-modernbert]
---
Code, data and results: https://github.com/samaddmirzaa/upheld-london
"""

# The same versions as on this computer, where the app was tested. The Space chooses the PyTorch that fits its GPUs
PACKAGES = ['beautifulsoup4', 'langchain-aws', 'langgraph', 'numpy', 'pandas', 'scikit-learn', 'transformers']
requirements = '\n'.join([f'{name}=={version(name)}' for name in PACKAGES] + ['torch'])

files = {'README.md': README.encode(), 'requirements.txt': requirements.encode(), 'app.py': ROOT / 'app.py'}
files |= {f'upheld/{path.name}': path for path in (ROOT / 'src' / 'upheld').glob('*.py')}
HfApi().create_commit(
    SPACE, [CommitOperationAdd(name, content) for name, content in files.items()],
    commit_message='Update the app', repo_type='space')
print(f'{len(files)} files sent. Watch it start: https://huggingface.co/spaces/{SPACE}')
