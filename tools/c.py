import sys,os,shutil; sys.path.insert(0,"."); os.makedirs("hycom",exist_ok=True)
import nextsim as n; n.north=lambda cm:[]; n.main(); shutil.copytree("hycom/euro","out/euro")
