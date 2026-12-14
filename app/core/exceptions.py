"""Domain errors. Each one carries the HTTP status the API should answer with."""


class AppError(Exception):
    status_code: int = 500


class UnsupportedDocumentError(AppError):
    status_code = 415


class EmptyDocumentError(AppError):
    status_code = 422


class DocumentNotFoundError(AppError):
    status_code = 404


class ConfigurationError(AppError):
    status_code = 500
