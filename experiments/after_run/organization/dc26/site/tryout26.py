from compare26 import *
def run(item):
    states={k:physical(k) for k in item['models']}
    return sweep(states,prior('bank'),item,True)
