from neurdbrt.model import register_model

from .builder import PTNASModelBuilder
from .stateful import StatefulPTNAS


def neurdb_on_start():
    register_model("ptnas", PTNASModelBuilder)
    # start the CPU workers of the filtering phase now, not in the first search
    from .filtering import prewarm

    prewarm(background=True)
