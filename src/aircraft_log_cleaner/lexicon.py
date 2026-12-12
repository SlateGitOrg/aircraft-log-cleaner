"""Domain tables: ATA chapters and components, the seed abbreviation dictionary and the word lists
that the synthetic tech-log and manual generators draw from.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Component:
    ata: int
    name: str
    gauge: bool = False  # has an indication (pressure, temperature, quantity, EGT)
    engine: bool = False  # entries carry a left/right/#n engine position

    @property
    def key(self) -> tuple[int, str]:
        return (self.ata, self.name)


COMPONENTS: tuple[Component, ...] = (
    # ATA 21 air conditioning
    Component(21, "cabin temperature", gauge=True),
    Component(21, "pack valve"),
    Component(21, "recirculation fan"),
    Component(21, "cabin pressure controller"),
    Component(21, "avionics ventilation fan"),
    Component(21, "cooling unit"),
    # ATA 24 electrical power
    Component(24, "generator", engine=True),
    Component(24, "battery charger"),
    Component(24, "bus tie contactor"),
    Component(24, "generator control unit", engine=True),
    Component(24, "transformer rectifier unit"),
    Component(24, "battery temperature", gauge=True),
    # ATA 27 flight controls
    Component(27, "aileron trim actuator"),
    Component(27, "flap position sensor"),
    Component(27, "elevator feel unit"),
    Component(27, "rudder trim actuator"),
    Component(27, "spoiler panel"),
    Component(27, "slat position sensor"),
    # ATA 29 hydraulic power
    Component(29, "hydraulic pressure", gauge=True),
    Component(29, "hydraulic quantity", gauge=True),
    Component(29, "hydraulic pump", engine=True),
    Component(29, "hydraulic reservoir"),
    Component(29, "hydraulic filter"),
    Component(29, "hydraulic accumulator"),
    # ATA 32 landing gear
    Component(32, "nose wheel steering"),
    Component(32, "brake temperature", gauge=True),
    Component(32, "brake wear pin"),
    Component(32, "tire pressure", gauge=True),
    Component(32, "main gear actuator"),
    Component(32, "gear door actuator"),
    # ATA 36 pneumatic
    Component(36, "bleed air pressure", gauge=True, engine=True),
    Component(36, "bleed valve", engine=True),
    Component(36, "precooler", engine=True),
    Component(36, "bleed air temperature", gauge=True, engine=True),
    Component(36, "duct leak detector"),
    Component(36, "pressure regulator"),
    # ATA 49 auxiliary power unit
    Component(49, "apu oil pressure", gauge=True),
    Component(49, "apu starter"),
    Component(49, "apu generator"),
    Component(49, "apu inlet door"),
    Component(49, "apu fuel pump"),
    Component(49, "apu egt", gauge=True),
    # ATA 79 engine oil
    Component(79, "oil pressure", gauge=True, engine=True),
    Component(79, "oil temperature", gauge=True, engine=True),
    Component(79, "oil quantity", gauge=True, engine=True),
    Component(79, "oil filter", engine=True),
    Component(79, "oil cooler", engine=True),
    Component(79, "chip detector", engine=True),
    # ATA 80 starting
    Component(80, "starter valve", engine=True),
    Component(80, "starter", engine=True),
    Component(80, "start egt", gauge=True, engine=True),
    Component(80, "ignition exciter", engine=True),
    Component(80, "starter duct", engine=True),
    Component(80, "start selector", engine=True),
)

ATA_CHAPTERS: tuple[int, ...] = tuple(sorted({c.ata for c in COMPONENTS}))

# Generic keywords used when no component phrase is found in an entry.
ATA_KEYWORDS: dict[str, int] = {
    "cabin": 21,
    "avionics": 21,
    "battery": 24,
    "generator": 24,
    "aileron": 27,
    "flap": 27,
    "elevator": 27,
    "rudder": 27,
    "spoiler": 27,
    "slat": 27,
    "hydraulic": 29,
    "brake": 32,
    "tire": 32,
    "gear": 32,
    "steering": 32,
    "bleed": 36,
    "precooler": 36,
    "apu": 49,
    "oil": 79,
    "chip": 79,
    "starter": 80,
    "ignition": 80,
}

# ---------------------------------------------------------------------------------------------
# Seed abbreviation dictionary: intended word (or phrase) -> abbreviations, most common first.
# ---------------------------------------------------------------------------------------------

_ABBREVIATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("replace", ("REPL",)),
    ("replaced", ("REPLD", "RPLD")),
    ("replacement", ("REPLMT",)),
    ("inspect", ("INSP",)),
    ("inspected", ("INSPD",)),
    ("inspection", ("INSPN",)),
    ("check", ("CK",)),
    ("checked", ("CKD",)),
    ("adjust", ("ADJ",)),
    ("adjusted", ("ADJD",)),
    ("clean", ("CLN",)),
    ("cleaned", ("CLND",)),
    ("test", ("TST",)),
    ("tested", ("TSTD",)),
    ("rectify", ("RECT",)),
    ("rectified", ("RECTD",)),
    ("service", ("SVC",)),
    ("serviced", ("SVCD",)),
    ("lubricated", ("LUBD",)),
    ("tightened", ("TGHTD",)),
    ("operational", ("OPS", "OPNL")),
    ("functional", ("FUNC", "FCTNL")),
    ("satisfactory", ("SAT", "SATIS")),
    ("serviceable", ("SVCBL",)),
    ("unserviceable", ("U/S", "UNSVC")),
    ("inoperative", ("INOP",)),
    ("intermittent", ("INTMT", "INTERMIT")),
    ("fluctuating", ("FLUCT", "FLUCTG")),
    ("indication", ("IND", "INDCN")),
    ("indicator", ("IND", "INDCTR")),
    ("pressure", ("PRESS", "PRESSR")),
    ("press", ("PRESS",)),
    ("temperature", ("TEMP", "TEMPR")),
    ("temporary", ("TEMP", "TEMPY")),
    ("reference", ("REF",)),
    ("refrigerant", ("REF", "REFRIG")),
    ("quantity", ("QTY", "QUANT")),
    ("engine", ("ENG", "ENGN")),
    ("hydraulic", ("HYD", "HYDR")),
    ("transmitter", ("XMTR",)),
    ("transducer", ("XDCR",)),
    ("connector", ("CONN", "CONNR")),
    ("wiring", ("WIRG",)),
    ("harness", ("HARN", "HRNS")),
    ("left", ("L/H", "LH")),
    ("right", ("R/H", "RH")),
    ("high", ("HI",)),
    ("low", ("LO",)),
    ("in accordance with", ("IAW",)),
    ("no fault found", ("NFF",)),
    ("part number", ("P/N", "PN")),
    ("carried out", ("C/O",)),
    ("without", ("W/O",)),
    ("aileron", ("AIL",)),
    ("elevator", ("ELEV",)),
    ("rudder", ("RUD",)),
    ("spoiler", ("SPLR",)),
    ("actuator", ("ACTR", "ACTUR")),
    ("generator", ("GEN",)),
    ("battery", ("BATT", "BTRY")),
    ("contactor", ("CNTCTR",)),
    ("controller", ("CTLR", "CNTLR")),
    ("position", ("POS", "POSN")),
    ("assembly", ("ASSY",)),
    ("bearing", ("BRG",)),
    ("bracket", ("BRKT",)),
    ("vibrating", ("VIBG",)),
    ("leaking", ("LKG",)),
    ("overheating", ("OVHT", "OHTG")),
    ("exceeded", ("EXCD",)),
    ("detector", ("DET", "DETR")),
    ("regulator", ("REG", "REGR")),
    ("reservoir", ("RESVR", "RSVR")),
    ("accumulator", ("ACCUM", "ACCUMR")),
    ("cooler", ("CLR",)),
    ("ignition", ("IGN", "IGNTN")),
    ("exciter", ("EXCTR",)),
    ("switch", ("S/W", "SWTCH")),
    ("deferred", ("DEF", "DEFD")),
    ("ground", ("GND",)),
    ("corroded", ("CORR", "CORRD")),
    ("damaged", ("DMGD", "DAMGD")),
    ("applied", ("APPLD",)),
    ("fitted", ("FTD", "FITD")),
    ("cabin", ("CAB",)),
    ("recirculation", ("RECIRC",)),
    ("ventilation", ("VENT",)),
    ("steering", ("STRG",)),
    ("precooler", ("PRCLR",)),
    ("avionics", ("AVNCS",)),
    ("transformer", ("XFMR",)),
    ("rectifier", ("RECTR",)),
    ("charger", ("CHGR",)),
    ("sensor", ("SENS",)),
    ("limit", ("LIM",)),
    ("reading", ("RDG", "RDNG")),
    ("failed", ("FLD", "FAILD")),
    ("cracked", ("CRKD", "CRACKD")),
    ("loose", ("LSE",)),
    ("sticking", ("STKG",)),
    ("noisy", ("NSY",)),
    ("flickering", ("FLKR", "FLICKG")),
    ("erratic", ("ERR", "ERRAT")),
    ("torqued", ("TRQD",)),
    ("lamp", ("LP",)),
    ("function", ("FUNCT",)),
    ("manual", ("MAN",)),
    ("seal", ("SL",)),
    ("fuse", ("FS",)),
    ("relay", ("RLY",)),
    ("fitting", ("FTG",)),
    ("clamp", ("CLP",)),
    ("gasket", ("GSKT",)),
    ("filter", ("FLT",)),
    ("valve", ("V/V",)),
    ("pump", ("PMP",)),
    ("door", ("DR",)),
    ("duct", ("DCT",)),
    ("starter", ("STRTR",)),
    ("selector", ("SEL", "SLCTR")),
    ("panel", ("PNL",)),
    ("nose", ("NS",)),
)

SEED_DICTIONARY: dict[str, tuple[str, ...]] = {}
for _word, _abbrs in _ABBREVIATIONS:
    for _abbr in _abbrs:
        SEED_DICTIONARY[_abbr] = (*SEED_DICTIONARY.get(_abbr, ()), _word)

ABBREVIATIONS_OF: dict[str, tuple[str, ...]] = dict(_ABBREVIATIONS)

# Observed tokens whose meaning depends on context.
AMBIGUOUS_TOKENS: tuple[str, ...] = ("TEMP", "PRESS", "IND", "REF")

# ---------------------------------------------------------------------------------------------
# Entry templates
# ---------------------------------------------------------------------------------------------

ENGINE_POSITIONS = ("left engine", "right engine", "engine #1", "engine #2")
SIDE_POSITIONS = ("left", "right", "")

GAUGE_READINGS = ("high", "low", "fluctuating", "exceeded limit")
INDICATION_SYMPTOMS = (
    "fluctuating",
    "erratic",
    "intermittent",
    "flickering",
    "reading high",
    "reading low",
)
INDICATOR_SYMPTOMS = ("inoperative", "unserviceable", "failed", "cracked", "loose")
PART_SYMPTOMS = (
    "leaking",
    "inoperative",
    "failed",
    "noisy",
    "vibrating",
    "overheating",
    "intermittent",
    "sticking",
    "corroded",
    "loose",
    "damaged",
    "unserviceable",
)

ACTIONS = (
    "replaced",
    "inspected",
    "cleaned",
    "adjusted",
    "tested",
    "serviced",
    "rectified",
    "lubricated",
    "tightened",
    "checked",
    "torqued",
)
PARTS = (
    "transmitter",
    "transducer",
    "sensor",
    "connector",
    "filter",
    "valve",
    "seal",
    "gasket",
    "harness",
    "lamp",
    "switch",
    "bearing",
    "clamp",
    "fuse",
    "relay",
    "fitting",
    "bracket",
    "wiring",
    "detector",
    "regulator",
    "assembly",
    "pump",
)
CHECKS = (
    "operational check good",
    "operational check satisfactory",
    "leak check good",
    "functional test satisfactory",
    "ground run satisfactory",
    "serviceable",
)
REPAIR_KINDS = ("repair", "fix", "patch", "seal")
REPAIR_STATES = ("carried out", "applied", "fitted")
REFERENCES = ("amm", "wdm", "sb")
