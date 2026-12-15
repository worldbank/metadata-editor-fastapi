# Geospatial Endpoints – Installation Guide

The geospatial features are **optional**. They use [geometadatatools](https://github.com/worldbank/geometadatatools), which is installed with `pip` in the same environment as the application. GDAL is included; it doesn't have to be installed separately, and conda is not required.

---

## Install

1. Set up the application as described in [README.md](README.md#installation), in a conda environment or a virtual environment with Python 3.11 or later.
2. With that environment active, install the geospatial packages:

```bash
pip install -r requirements-geospatial.txt
```

3. Verify the installation:

```bash
python -c "import geometadatatools; print('Geospatial OK')"
```

4. Restart the application.

> For production deployments on Linux, run the application as a managed systemd service.  
> → See the [Linux Service Installation Guide](deploy/linux/README.md)

---

## Upgrading from an earlier version

Earlier versions used a copy of the library in `external/geometadatatools` and needed GDAL and Fiona from `conda-forge`. Neither is used anymore.

Create a new environment rather than adding the packages to the old one, because GDAL libraries from conda and from pip can conflict in the same environment:

```bash
conda create -n metadata-editor-new python=3.11 -y
conda activate metadata-editor-new
pip install -r requirements.txt
pip install -r requirements-geospatial.txt
```

Then use the new environment for the application: set `CONDA_ENV_NAME=metadata-editor-new` for `start.sh` / `start.bat`, or install the service again with the Python path of the new environment.

---

## Using start.sh / start.bat with Conda

The project ships with `start.sh` (macOS/Linux) and `start.bat` (Windows) scripts that manage the application as a background process, including auto-detection of your Python environment.

### How environment detection works

Both scripts check for a Python environment in this order:

| Priority | Source | Condition |
|----------|--------|-----------|
| 1 | Conda env by name | A conda env named `metadata-editor` (or `$CONDA_ENV_NAME`) exists |
| 2 | Active conda env | `CONDA_DEFAULT_ENV` is set (you ran `conda activate` beforehand) |
| 3 | Virtual env `.venv` | `.venv/` directory exists in the project root |
| 4 | System Python | Any `python3.x` on PATH with uvicorn installed |

### macOS / Linux

If you created a conda environment named `metadata-editor`, the script detects it automatically — no manual activation required:

```bash
./start.sh        # auto-detects the 'metadata-editor' conda env
./stop.sh         # stop the background process
```

To use a different conda environment name:

```bash
CONDA_ENV_NAME=my-custom-env ./start.sh
```

### Windows

```bat
start.bat         :: auto-detects the 'metadata-editor' conda env
stop.bat          :: stop the background process
```

To use a different conda environment name:

```bat
set CONDA_ENV_NAME=my-custom-env
start.bat
```

> **Note:** On Windows, `start.bat` uses PowerShell's `Start-Process` to launch uvicorn in the background and capture its PID. PowerShell 5.1+ (included in Windows 10/11) is required.

### Verifying which environment was detected

Both scripts print the detected environment source at startup:

```
[INFO]   Environment: conda:metadata-editor
```

Possible values are `conda:<name>`, `conda-active:<name>`, `venv`, `system`, or `system-uvicorn`.

---

## Troubleshooting

### "Geospatial features require additional packages"
The packages are not installed in the environment that runs the application. Check which environment the start script reports, activate it and run `pip install -r requirements-geospatial.txt`.

### A file format is not supported
The included GDAL doesn't read ECW, MrSID and HDF4 files. Convert them first, for example to GeoTIFF.
