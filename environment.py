import platform
import json
from importlib.metadata import version, PackageNotFoundError
from config import SEED

def record_environment(ROOT):
    import platform
    from importlib.metadata import version, PackageNotFoundError
    core_packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'catboost', 'shap', 'matplotlib', 'seaborn', 'threadpoolctl', 'ipython']
    optional_packages = ['jupyter', 'notebook', 'jupyterlab', 'ipykernel']
    package_versions = {}
    for package in core_packages + optional_packages:
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = None
    software_environment = {'python': platform.python_version(), 'platform': platform.platform(), 'random_seed': SEED, 'packages': package_versions}
    (ROOT / 'software_environment.json').write_text(json.dumps(software_environment, indent=2), encoding='utf-8')
    (ROOT / 'requirements.txt').write_text(''.join((f'{p}=={package_versions[p]}\n' for p in core_packages if package_versions[p] is not None)), encoding='utf-8')
    print(json.dumps(software_environment, indent=2))
