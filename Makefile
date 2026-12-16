# Reproduce the paper: `make help` lists the targets. The notebooks run in place with nbconvert, so their outputs,
# results and figures are replaced by the new run.

PYTHON ?= python
JUPYTER ?= jupyter
RUN := $(JUPYTER) nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1
NB := notebooks

.PHONY: help install smoke tables figure1 toy wk-sim real large-scale scores diagnostics case-studies \
        amortized hmc-scaling sensitivity all

help:
	@echo "Setup and checks"
	@echo "  make install       install the package with all extras, and CmdStan 2.32.2"
	@echo "  make smoke         a one-minute check of the installation, which writes nothing"
	@echo "  make tables        every table and Figure 6 from the stored results, in seconds"
	@echo "  make figure1       Figure 1 (needs pdflatex)"
	@echo "Sections 5 and 6, Appendices SM3-SM6 (CPU)"
	@echo "  make toy           toy example: Figures 2, 3, SM1, SM2 and Table 3 (6 min)"
	@echo "  make wk-sim        WK simulation: Figures 4, 5, SM3-SM6 and Table 3 (8 min)"
	@echo "  make real          real data: Section 6, Table 3 and Figures SM7-SM9 (8 min)"
	@echo "  make large-scale   100 individuals: Figure SM10 (9 min)"
	@echo "  make scores        Table 2 and Table SM4, from the scores saved by toy, wk-sim and real"
	@echo "  make diagnostics   Table SM5, from the diagnostics saved by the notebooks above"
	@echo "  make case-studies  all of the above, in order"
	@echo "Section 7 and Appendices SM7-SM8 (CUDA GPU)"
	@echo "  make amortized     Table 4, Figures 6 and 7, Appendices SM7.4-SM7.5 (about 3 h; trains the flow and runs NUTS)"
	@echo "  make hmc-scaling   Appendix SM7.6 (1 h 25 min, CPU)"
	@echo "  make sensitivity   Appendix SM8 (about 1 h 30 min)"
	@echo "  make all           everything"

install:
	$(PYTHON) -m pip install -e ".[amortized,notebooks]"
	$(PYTHON) -c "import cmdstanpy; cmdstanpy.install_cmdstan(version='2.32.2')"

smoke:
	$(PYTHON) scripts/smoke_test.py

tables:
	$(RUN) $(NB)/prediction_scores.ipynb $(NB)/WK_amortized_figure.ipynb
	$(PYTHON) -m hiercal.diagnostics_table
	$(PYTHON) scripts/atau_sensitivity.py --part tables > /dev/null

figure1:
	$(PYTHON) scripts/make_model_overview.py
	cd figures && pdflatex -interaction=nonstopmode model_overview.tex > /dev/null

toy:
	$(RUN) $(NB)/toy_paper_code.ipynb $(NB)/toy_appendix.ipynb

wk-sim:
	$(RUN) $(NB)/WK_simulation_study.ipynb
	$(RUN) $(NB)/WK_simulation_study_appendix.ipynb

real:
	$(RUN) $(NB)/WK_real_data.ipynb $(NB)/WK_real_data_predictions.ipynb

large-scale:
	$(RUN) $(NB)/large_scale_exp.ipynb

scores:
	$(RUN) $(NB)/prediction_scores.ipynb

diagnostics:
	$(PYTHON) -m hiercal.diagnostics_table

case-studies: toy wk-sim real large-scale scores diagnostics

amortized:
	$(RUN) $(NB)/WK_amortized_paper_prior.ipynb
	$(RUN) $(NB)/WK_amortized_replicates.ipynb
	$(RUN) $(NB)/WK_amortized_population_size.ipynb
	$(RUN) $(NB)/WK_amortized_figure.ipynb

hmc-scaling:
	$(RUN) $(NB)/WK_hierarchical_scaling.ipynb

sensitivity:
	$(PYTHON) scripts/atau_sensitivity.py --part case
	$(PYTHON) scripts/atau_sensitivity.py --part stage1
	$(PYTHON) scripts/atau_sensitivity.py --part stage2
	$(PYTHON) scripts/atau_sensitivity.py --part tables

all: case-studies amortized hmc-scaling sensitivity figure1
