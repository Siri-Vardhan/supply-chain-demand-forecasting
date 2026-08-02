from setuptools import setup, find_packages

setup(
    name='supply_chain_demand_forecasting',
    version='0.1.0',
    description='Forecasting and inventory optimization platform for supply chain data.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'pandas',
        'numpy',
        'matplotlib',
        'plotly',
        'seaborn',
        'scikit-learn',
        'lightgbm',
        'xgboost',
        'catboost',
        'shap',
        'sqlalchemy',
        'jupyter',
        'streamlit',
        'statsmodels',
        'prophet',
        'openpyxl',
    ],
)
