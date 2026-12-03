import json, uuid, os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

with open('experiments.ipynb') as f:
    nb = json.load(f)

fasc_md = nb['cells'][7]
fasc_code = nb['cells'][8]

assert fasc_md['cell_type'] == 'markdown' and 'fascicle' in ''.join(fasc_md['source']).lower()
assert fasc_code['cell_type'] == 'code' and 'fasc_imgs_v1' in ''.join(fasc_code['source'])

del nb['cells'][7:9]

with open('experiments.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)
    f.write('\n')
print('experiments.ipynb restored to apo-only, cells:', len(nb['cells']))

setup_imports = {
    'cell_type': 'code', 'id': uuid.uuid4().hex[:12], 'metadata': {},
    'execution_count': None, 'outputs': [],
    'source': [
        'from src.experiment_log import *\n',
        'from src.Attention_gates_UNet import *\n',
        'from src.Self_Attention_UNet import *\n',
        'from datetime import datetime\n'
    ]
}
setup_device = {
    'cell_type': 'code', 'id': uuid.uuid4().hex[:12], 'metadata': {},
    'execution_count': None, 'outputs': [],
    'source': ["device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n", 'print(device)']
}
title_md = {
    'cell_type': 'markdown', 'id': uuid.uuid4().hex[:12], 'metadata': {},
    'source': [
        '# Fascicle experiments\n',
        '\n',
        'Mirrors the apo baseline in experiments.ipynb, same hyperparameters, '
        'but trained on fasc_imgs_v1/fasc_masks_v1 for a direct apo-vs-fasc comparison.'
    ]
}
fasc_md['source'] = ['### fascicle experiment - stage 1 (unfiltered, naive random split)']

new_nb = {
    'cells': [title_md, setup_imports, setup_device, fasc_md, fasc_code],
    'metadata': nb.get('metadata', {}),
    'nbformat': nb.get('nbformat', 4),
    'nbformat_minor': nb.get('nbformat_minor', 5)
}

with open('fascicle_experiments.ipynb', 'w') as f:
    json.dump(new_nb, f, indent=1)
    f.write('\n')
print('fascicle_experiments.ipynb created, cells:', len(new_nb['cells']))
