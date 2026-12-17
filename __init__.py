from . import main
from .cma import operator as cma_operator

def register():
    main.register()
    cma_operator.register()

def unregister():
    cma_operator.unregister()
    main.unregister()