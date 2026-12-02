import sys, nbformat as nbf
def build(path, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0]=="md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    nb.metadata["kernelspec"] = {"name":"python3","display_name":"Python 3","language":"python"}
    nbf.write(nb, path)
