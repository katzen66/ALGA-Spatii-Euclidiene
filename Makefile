ifeq ($(OS),Windows_NT)
	SEP := ;
	SYS_PYTHON := python
	VENV_PYTHON := venv/Scripts/python.exe
else
	SEP := :
	SYS_PYTHON := python3
	VENV_PYTHON := venv/bin/python
endif

APP_NAME := demo_r3
WINEPREFIX ?= $(HOME)/.wine-py
WINE_PYTHON := WINEPREFIX=$(WINEPREFIX) WINEDEBUG=-all wine C:\\Python312\\python.exe

.PHONY: venv install install-win run edit exe exe-win test-win clean

venv: $(VENV_PYTHON)

$(VENV_PYTHON):
	$(SYS_PYTHON) -m venv venv

install: $(VENV_PYTHON)
	$(VENV_PYTHON) -m pip install -r requirements.txt

install-win:
	$(WINE_PYTHON) -m pip install --no-cache-dir -r requirements.txt

run:
	$(VENV_PYTHON) -m marimo run app.py

run-server:
	$(VENV_PYTHON) -m marimo run app.py --host 0.0.0.0 --allow-origins '*' --base-url /alga-project

edit:
	$(VENV_PYTHON) -m marimo edit app.py

APP_DATA := app.py config.py content_utils.py linalg_utils.py signal_utils.py plots.py
APP_DATA_DIRS := teorie
ADD_DATA = $(foreach f,$(APP_DATA),--add-data "$(f)$(SEP).") $(foreach d,$(APP_DATA_DIRS),--add-data "$(d)$(SEP)$(d)")
ADD_DATA_WIN = $(foreach f,$(APP_DATA),--add-data "$(f);.") $(foreach d,$(APP_DATA_DIRS),--add-data "$(d);$(d)")

PYINSTALLER_FLAGS := --onefile --name $(APP_NAME) \
	--collect-all marimo \
	--collect-all pymdownx \
	--collect-all markdown \
	--hidden-import pygments.styles.default \
	--exclude-module tkinter --exclude-module _tkinter \
	--exclude-module jedi --exclude-module parso \
	--exclude-module pydoc \
	--exclude-module marimo._tutorials

exe:
	$(VENV_PYTHON) -m PyInstaller $(PYINSTALLER_FLAGS) $(ADD_DATA) \
		run.py

exe-win:
	$(WINE_PYTHON) -m PyInstaller $(PYINSTALLER_FLAGS) $(ADD_DATA_WIN) \
		run.py

test-win:
	WINEPREFIX=$(WINEPREFIX) WINEDEBUG=-all wine dist/$(APP_NAME).exe

clean:
	rm -rf build dist $(APP_NAME).spec __pycache__
