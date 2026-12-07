class GAES4QCOError(Exception):
    """Exceção base do domínio GAES4QCO."""


class InvalidConfigurationError(GAES4QCOError):
    """Erro de validação de configuração experimental ou parâmetros de fase."""


class QuantumExecutionError(GAES4QCOError):
    """Erro encapsulado de transpilação ou execução no backend quântico."""


class TargetCircuitError(GAES4QCOError):
    """Erro de carregamento ou construção de estado/circuito alvo."""
