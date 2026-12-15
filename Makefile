fast: 
	pdflatex main.tex

all: 
	pdflatex main.tex
	bibtex main.aux
	pdflatex main.tex
	pdflatex main.tex

work:
	evince main.pdf 2>/dev/null &
	vim main.tex

exercises:
	$(MAKE) -C exercises

projects:
	$(MAKE) -C projects

tutorials:
	$(MAKE) -C tutorials

slides:
	$(MAKE) -C slides

.PHONY: fast all work exercises projects tutorials slides
