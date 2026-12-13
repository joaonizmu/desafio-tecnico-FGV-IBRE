import html
import re

BLOCOS = r"(?is)<(script|style).*?</\1>|<!--.*?-->"
TAGS = r"<[^>]+>"
RODAPES = (r"(?s)(Leia também|Assine|Receba as notícias|Proibida a reprodução"
           r"|Todos os direitos|Publicidade|Fonte:).*")
CABECALHOS = (r"^(Por Redação \| \d{1,2} de \w+ de \d{4}"
              r"|Atualizado em \S+ \S+"
              r"|Publicado em: \S+ às \S+"
              r"|\[[^\]]+\]"
              r"|\d{2}/\d{2}/\d{4}( – Nota à Imprensa| - \S+ \| Economia)?)\s*")


def limpar_texto(texto: str) -> str:
    """Remove HTML, rodapés, espaços repetidos e cabeçalhos com data."""
    texto = re.sub(BLOCOS, " ", texto)
    texto = html.unescape(re.sub(TAGS, " ", texto))
    texto = re.sub(RODAPES, " ", texto)
    texto = " ".join(texto.split())
    texto = re.sub(r"\s+([.,;:!?])", r"\1", texto)
    return re.sub(CABECALHOS, "", texto)