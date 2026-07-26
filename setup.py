from setuptools import setup, find_packages

setup(
    name="llm-contrast",
    version="0.1.0",
    packages=find_packages(),
    entry_points={"console_scripts": ["llm-contrast=llm_contrast.__main__:main"]},
    install_requires=[
        "anthropic>=0.25.0",
        "openai>=1.30.0",
        "httpx>=0.27.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "numpy>=1.26.0",
        "typer[all]>=0.12.0",
        "python-dotenv>=1.0.0",
    ],
    extras_require={
        "local-embed": ["sentence-transformers>=3.0.0"],
    },
)
