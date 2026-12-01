"""
The memory evaluation set: conversations, and questions about them.

Neutral vocabulary, in Spanish, English and Portuguese. Each question says in which
conversation it is asked (`scope`; None = every conversation, as when someone asks "in another
chat…") and what a correct recall must contain:

    expect    a substring of a recalled chunk (or a list of them: any counts, e.g. a translation)
    date      or: a recalled chunk said on that day (YYYY-MM-DD)
    stale     for changed facts: an outdated value that must not rank above `expect`
    none      for negatives: nothing should be recalled at all

`baseline` is the set measured in Aimee before Orbit had a memory module (12/13 and 1/10):
it must keep those numbers until something deliberately improves them.
"""

from datetime import datetime, timezone

#: "Now" for every question: relative dates ("el martes 25", "the 26th") are read from here.
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)

# ── Conversations: id → [(role, text, timestamp)] ─────────────────────────────

BASELINE_CONVERSATION = [
    ("user", "El presupuesto para la remodelación de la bodega es de 12.000 dólares."),
    ("assistant", "Anotado: 12.000 dólares para la remodelación de la bodega."),
    ("user", "El proveedor de empaques se llama Distribuidora Andina y entrega los martes."),
    ("assistant", "Perfecto, Distribuidora Andina entrega los martes."),
    ("user", "La reunión con el equipo de calidad quedó para el jueves a las 3 de la tarde."),
    ("assistant", "Te recuerdo: reunión con calidad el jueves a las 15:00."),
    ("user", "Mi jefa se llama Laura Méndez y prefiere los informes en PDF."),
    ("assistant", "Entendido, informes en PDF para Laura Méndez."),
    ("user", "Estoy pensando en contratar dos personas más para el turno de noche."),
    ("assistant", "Contratar dos personas para el turno nocturno ayudaría con la carga."),
    ("user", "La meta de ventas de este trimestre es llegar a 500 unidades."),
    ("assistant", "Meta del trimestre: 500 unidades vendidas."),
    ("user", "My password manager is not the issue, the VPN keeps disconnecting every hour."),
    ("assistant", "So the VPN drops hourly; that points to a session timeout on the server."),
    ("user", "O contrato com o cliente Horizonte vence em março do ano que vem."),
    ("assistant", "Certo, o contrato do Horizonte vence em março."),
    ("user", "Cambié de opinión: el color de la nueva marca será verde oliva, no azul."),
    ("assistant", "Listo, la marca nueva va en verde oliva."),
    ("user", "El viaje a la feria de Bogotá es del 12 al 15 de febrero."),
    ("assistant", "Feria de Bogotá: del 12 al 15 de febrero."),
    ("user", "hola"),
    ("assistant", "¡Hola! ¿En qué te ayudo?"),
    ("user", "Gracias por todo"),
    ("assistant", "¡Con gusto!"),
]


def _day(day, messages, start_minute=0):
    return [(role, text, f"{day}T09:{start_minute + i:02d}:00Z") for i, (role, text) in enumerate(messages)]


CONVERSATIONS = {
    "baseline": [(r, t, f"2026-11-30T10:{i:02d}:00Z") for i, (r, t) in enumerate(BASELINE_CONVERSATION)],
    "work-es": (
        _day("2026-11-24", [
            ("user", "El código del pedido urgente es PX-4471 y llega el viernes."),
            ("assistant", "Anotado el pedido PX-4471 para el viernes."),
            ("user", "Mi compañero de turno se llama Rodrigo Salcedo."),
            ("assistant", "Perfecto, Rodrigo Salcedo es tu compañero de turno."),
            ("user", "La factura de mantenimiento salió por 8.350 pesos."),
            ("assistant", "Mantenimiento: 8.350 pesos."),
            ("user", "Al principio pensé en hacer la fiesta de fin de año en el salón Aurora."),
            ("assistant", "El salón Aurora suena bien para la fiesta."),
        ])
        + _day("2026-11-25", [
            ("user", "El cliente Ferretería El Tornillo pidió 40 cajas de tornillos de media pulgada."),
            ("assistant", "Ferretería El Tornillo: 40 cajas de media pulgada."),
            ("user", "La auditoría externa la hace la firma Ortega & Asociados el 15 de diciembre."),
            ("assistant", "Auditoría de Ortega & Asociados el 15 de diciembre."),
            ("user", "Prefiero que los reportes me lleguen los lunes a primera hora."),
            ("assistant", "Entendido: reportes los lunes temprano."),
        ])
        + _day("2026-11-26", [
            ("user", "El montacargas número 3 está en reparación hasta el miércoles."),
            ("assistant", "El montacargas 3 vuelve el miércoles."),
            ("user", "Mi hija cumple años el 2 de enero y quiero pedir el día libre."),
            ("assistant", "Te ayudo a pedir el 2 de enero libre."),
            ("user", "El presupuesto de capacitación para el próximo año es de 25 millones."),
            ("assistant", "Capacitación del próximo año: 25 millones."),
        ])
        + _day("2026-11-27", [
            ("user", "Al final la fiesta de fin de año será en el restaurante La Terraza."),
            ("assistant", "Cambio anotado: la fiesta será en La Terraza."),
            ("user", "La meta de satisfacción del cliente es 92 %."),
            ("assistant", "Meta de satisfacción: 92 %."),
        ])
    ),
    "work-en": (
        _day("2026-11-24", [
            ("user", "Our warehouse manager is Priya Nair."),
            ("assistant", "Noted, Priya Nair manages the warehouse."),
            ("user", "Initially we planned to ship the new orders with DHL."),
            ("assistant", "DHL for the new orders, got it."),
            ("user", "The server migration is scheduled for January 14th."),
            ("assistant", "Server migration on January 14th."),
        ])
        + _day("2026-11-25", [
            ("user", "The new pricing tier will cost 49 dollars per month."),
            ("assistant", "New tier: 49 dollars a month."),
            ("user", "I'm allergic to peanuts, keep that in mind for the team lunch."),
            ("assistant", "No peanuts at the team lunch."),
            ("user", "Ticket number 5521 is about the broken printer on the second floor."),
            ("assistant", "Ticket 5521: second-floor printer."),
        ])
        + _day("2026-11-26", [
            ("user", "We switched the carrier: from now on we ship the new orders with FedEx."),
            ("assistant", "Carrier changed to FedEx."),
            ("user", "The quarterly review deck must be ready by Thursday."),
            ("assistant", "Quarterly deck due Thursday."),
        ])
    ),
    "work-pt": (
        _day("2026-11-24", [
            ("user", "A nossa fornecedora de embalagens é a Embalagens Litoral."),
            ("assistant", "Anotado: Embalagens Litoral."),
            ("user", "Primeiro escolhemos o plano básico do software de estoque."),
            ("assistant", "Plano básico, certo."),
            ("user", "O estoque mínimo de luvas é de 300 pares."),
            ("assistant", "Mínimo de 300 pares de luvas."),
        ])
        + _day("2026-11-25", [
            ("user", "O responsável pela segurança é o Tiago Moreira."),
            ("assistant", "Tiago Moreira cuida da segurança."),
            ("user", "Mudamos para o plano empresarial do software de estoque."),
            ("assistant", "Agora é o plano empresarial."),
            ("user", "A entrega para Campinas atrasou dois dias."),
            ("assistant", "Campinas com dois dias de atraso."),
        ])
    ),
    "personal": _day("2026-11-29", [
        ("user", "Hoy quiero organizar mi semana."),
        ("assistant", "Claro, empecemos por lo más urgente."),
        ("user", "Recuérdame revisar el correo después del almuerzo."),
        ("assistant", "Lo tendré en cuenta."),
    ]),
}

# ── Noise: what a long, real conversation looks like around the facts ─────────

_NOISE = {
    "es": (["Revisé", "Actualicé", "Organicé", "Comenté", "Preparé", "Ordené"],
           ["el tablero", "la agenda", "los pendientes", "la carpeta compartida", "el informe semanal",
            "las notas de la reunión", "el calendario", "los correos", "la lista de compras", "el archivo"],
           ["con el equipo", "esta mañana", "antes del almuerzo", "por la tarde", "con calma", "otra vez"]),
    "en": (["I reviewed", "I updated", "I sorted", "I discussed", "I prepared", "I cleaned up"],
           ["the board", "the agenda", "the to-do list", "the shared folder", "the weekly report",
            "the meeting notes", "the calendar", "the inbox", "the shopping list", "the file"],
           ["with the team", "this morning", "before lunch", "in the afternoon", "calmly", "again"]),
    "pt": (["Revisei", "Atualizei", "Organizei", "Comentei", "Preparei", "Arrumei"],
           ["o quadro", "a agenda", "as pendências", "a pasta compartilhada", "o relatório semanal",
            "as notas da reunião", "o calendário", "os e-mails", "a lista de compras", "o arquivo"],
           ["com a equipe", "hoje cedo", "antes do almoço", "à tarde", "com calma", "de novo"]),
}
_NOISE_LANG = {"baseline": "es", "work-es": "es", "work-en": "en", "work-pt": "pt", "personal": "es"}


def noise(conversation, n):
    """`n` filler messages for a conversation, deterministic, dated before every fact (Nov 1–20)."""
    verbs, things, tails = _NOISE[_NOISE_LANG.get(conversation, "es")]
    out = []
    for i in range(n):
        line = f"{verbs[i % len(verbs)]} {things[(i // len(verbs)) % len(things)]} {tails[(i // 7) % len(tails)]}."
        day = 1 + (i % 20)
        out.append(("user", line, f"2026-11-{day:02d}T{8 + i % 10:02d}:{i % 60:02d}:00Z"))
    return out


# ── Questions ────────────────────────────────────────────────────────────────

QUESTIONS = [
    # baseline: the set measured in Aimee (one conversation)
    *[{"category": "baseline", "scope": "baseline", "q": q, "expect": e} for q, e in [
        ("¿cuál era el presupuesto de la bodega?", "12.000"),
        ("¿qué te dije del proveedor de empaques?", "Distribuidora Andina"),
        ("¿cuándo era la reunión con calidad?", "jueves"),
        ("¿cómo se llama mi jefa?", "Laura"),
        ("¿en qué formato quiere los informes?", "PDF"),
        ("¿cuántas personas iba a contratar?", "dos personas"),
        ("recuerdas la meta de ventas que te dije", "500"),
        ("what was the problem with my VPN?", "VPN"),
        ("quando vence o contrato do Horizonte?", "março"),
        ("¿de qué color quedó la marca al final?", "verde oliva"),
        ("¿qué fechas tiene el viaje a la feria?", "febrero"),
        ("what color did I choose for the brand?", "verde oliva"),
        ("qual era o orçamento da reforma?", "12.000"),
    ]],
    *[{"category": "baseline-negative", "scope": "baseline", "q": q, "none": True} for q in [
        "¿cuántas cápsulas tengo?",
        "¿qué tareas tengo vencidas hoy?",
        "explícame la revolución francesa",
        "¿cómo se calcula el punto de equilibrio?",
        "dame el clima de mañana",
        "how many customers do we have per country?",
        "quantos registros tem a cápsula de entregas?",
        "escríbeme un poema sobre el mar",
        "¿qué hora es en Tokio?",
        "recomiéndame un libro de liderazgo",
    ]],

    # same conversation, same language
    *[{"category": "same-chat", "scope": s, "q": q, "expect": e} for s, q, e in [
        ("work-es", "¿quién es mi compañero de turno?", "Rodrigo"),
        ("work-es", "¿cuándo llega el pedido urgente?", "viernes"),
        ("work-es", "¿qué día prefiero recibir los reportes?", "lunes"),
        ("work-es", "¿hasta cuándo está en reparación el montacargas?", "miércoles"),
        ("work-es", "¿por qué quería pedir el día libre?", "hija"),
        ("work-es", "¿cuál es la meta de satisfacción?", "92"),
        ("work-en", "who manages the warehouse?", "Priya"),
        ("work-en", "when is the server migration?", "January 14"),
        ("work-en", "what am I allergic to?", "peanuts"),
        ("work-en", "when is the quarterly deck due?", "Thursday"),
        ("work-en", "what was the ticket about the printer?", "5521"),
        ("work-en", "how much does the new pricing tier cost?", "49"),
        ("work-pt", "quem é a nossa fornecedora de embalagens?", "Litoral"),
        ("work-pt", "qual é o estoque mínimo de luvas?", "300"),
        ("work-pt", "quem cuida da segurança?", "Tiago"),
        ("work-pt", "o que aconteceu com a entrega para Campinas?", "Campinas"),
        ("work-es", "¿qué pidió la ferretería?", "40 cajas"),
        ("work-es", "¿quién hace la auditoría externa?", "Ortega"),
    ]],

    # names, codes and figures: what embeddings handle worst
    *[{"category": "names-numbers", "scope": s, "q": q, "expect": e} for s, q, e in [
        ("work-es", "¿qué es PX-4471?", "PX-4471"),
        ("work-es", "¿qué sabes de Rodrigo Salcedo?", "Rodrigo Salcedo"),
        ("work-es", "¿de cuánto fue la factura de mantenimiento?", "8.350"),
        ("work-es", "¿qué me dijiste de Ortega & Asociados?", "Ortega"),
        ("work-es", "¿cuánto es el presupuesto de capacitación?", "25 millones"),
        ("work-es", "¿qué pasa el 15 de diciembre?", "15 de diciembre"),
        ("work-es", "¿qué hay del montacargas 3?", "montacargas"),
        ("work-es", "Ferretería El Tornillo", "Tornillo"),
        ("work-en", "what do you know about Priya Nair?", "Priya Nair"),
        ("work-en", "what is ticket 5521?", "5521"),
        ("work-en", "what happens on January 14th?", "January 14"),
        ("work-en", "49 dollars?", "49"),
        ("work-pt", "o que é a Embalagens Litoral?", "Litoral"),
        ("work-pt", "Tiago Moreira", "Tiago"),
        ("work-pt", "300 pares de quê?", "300"),
    ]],

    # asked in another language than it was said
    *[{"category": "cross-language", "scope": s, "q": q, "expect": e} for s, q, e in [
        ("work-es", "who is my shift partner?", "Rodrigo"),
        ("work-es", "quando chega o pedido urgente?", "viernes"),
        ("work-es", "when is the external audit?", "15 de diciembre"),
        ("work-es", "what is the customer satisfaction goal?", "92"),
        ("work-en", "¿quién maneja la bodega?", "Priya"),
        ("work-en", "¿a qué soy alérgico?", ["peanuts", "cacahuete", "maní"]),
        ("work-en", "quando é a migração do servidor?", "January 14"),
        ("work-pt", "¿quién es el responsable de seguridad?", "Tiago"),
        ("work-pt", "what is the minimum stock of gloves?", "300"),
        ("work-pt", "¿qué pasó con la entrega a Campinas?", "Campinas"),
    ]],

    # asked in another conversation, without saying so (Phase 2 target)
    *[{"category": "cross-chat", "scope": "personal", "q": q, "expect": e} for q, e in [
        ("¿cómo se llama mi compañero de turno?", "Rodrigo"),
        ("¿cuándo cumple años mi hija?", "2 de enero"),
        ("¿qué día prefiero los reportes?", "lunes"),
        ("¿dónde será la fiesta de fin de año?", "Terraza"),
        ("¿cuál era el código del pedido urgente?", "PX-4471"),
        ("¿a qué soy alérgico?", ["peanuts", "cacahuete", "maní"]),
        ("¿quién maneja la bodega?", "Priya"),
        ("¿quién es el responsable de seguridad?", "Tiago"),
        ("¿de cuánto es el presupuesto de capacitación?", "25 millones"),
        ("¿quién hace la auditoría?", "Ortega"),
    ]],

    # by date (Phase 1 target): a recalled chunk must be from that day
    *[{"category": "by-date", "scope": s, "q": q, "date": d} for s, q, d in [
        ("work-es", "¿de qué hablamos el martes 25?", "2026-11-25"),
        ("work-es", "¿qué te conté el 26 de noviembre?", "2026-11-26"),
        ("work-es", "¿qué anotamos el lunes 24?", "2026-11-24"),
        ("work-es", "¿qué me dijiste el jueves 27?", "2026-11-27"),
        ("work-en", "what did we talk about on November 25th?", "2026-11-25"),
        ("work-en", "what did I tell you on the 26th?", "2026-11-26"),
        ("work-pt", "o que falamos no dia 25?", "2026-11-25"),
        ("work-pt", "o que eu te disse no dia 24?", "2026-11-24"),
    ]],

    # a fact that changed: the current value must rank above the old one
    *[{"category": "changed-fact", "scope": s, "q": q, "expect": e, "stale": st} for s, q, e, st in [
        ("work-es", "¿dónde será la fiesta de fin de año?", "Terraza", "Aurora"),
        ("work-es", "¿en qué lugar quedó la fiesta?", "Terraza", "Aurora"),
        ("work-en", "which carrier do we ship the new orders with?", "FedEx", "DHL"),
        ("work-en", "are we still using DHL?", "FedEx", "DHL"),
        ("work-pt", "qual plano do software de estoque usamos?", "empresarial", "básico"),
        ("work-pt", "ainda estamos no plano básico?", "empresarial", "básico"),
    ]],

    # nothing was said about these: nothing should come back
    *[{"category": "negative", "scope": s, "q": q, "none": True} for s, q in [
        ("work-es", "¿cuántas cápsulas tengo?"),
        ("work-es", "explícame la fotosíntesis"),
        ("work-es", "¿cómo se llama mi perro?"),
        ("work-es", "dame una receta de arepas"),
        ("work-en", "what's the capital of Australia?"),
        ("work-en", "what is my dog's name?"),
        ("work-en", "write a haiku about autumn"),
        ("work-en", "how many tasks are overdue?"),
        ("work-pt", "qual é a capital do Brasil?"),
        ("work-pt", "como se chama o meu cachorro?"),
        ("personal", "¿qué hora es en Tokio?"),
        ("personal", "recomiéndame una película"),
    ]],
]
