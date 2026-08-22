from marshmallow import fields, Schema, EXCLUDE, missing
import datetime


class RequestInputFormatError(Exception):
    pass


class BaseSchema(Schema):
    class Meta:
        # 对未知字段的处理：
        # EXCLUDE: 直接扔掉位置字段；
        # INCLUDE: 接受未知字段；
        # RAISE: 抛出异常，默认的，当传入不需要的字段时会直接抛出异常
        unknown = EXCLUDE


class BaseDatabases(object):

    @staticmethod
    def filter_not(massage: dict, condition: object):
        return dict([(key, value) for key, value in massage.items() if value != condition])


class ObjectId(fields.Field):
    """
    自定义mongo的_id字段类型
    """

    def _deserialize(self, value, attr, data, **kwargs):
        try:
            return str(value)
        except Exception:
            raise RequestInputFormatError("invalid ObjectId `%s`" % value)

    def _serialize(self, value, attr, obj, **kwargs):
        if value is None:
            return missing
        return str(value)


class Time(fields.Field):
    """
    自定义mongo的time字段类型
    """

    def _deserialize(self, value, attr, data, **kwargs):
        return value

    def _serialize(self, value, attr, obj, **kwargs):
        if value is not None:
            try:
                datetime.datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
            except Exception:
                raise RequestInputFormatError("Incorrect data format, should be YYYY-MM-DD HH:mm:ss")

        return value


class List(fields.Field):
    """
    自定义List字段类型
    """

    def _deserialize(self, value, attr, data, **kwargs):
        if isinstance(value, str):
            try:
                return eval(value)
            except TypeError:
                return str(value)
        elif value is None:
            return value
        else:
            try:
                return eval(value.decode('utf-8'))
            except (AttributeError, TypeError):
                return str(value)

    def _serialize(self, value, attr, obj, **kwargs):
        if isinstance(value, str):
            try:
                return eval(value)
            except TypeError:
                return str(value)
        elif value is None:
            return value
        else:
            try:
                return eval(value.decode('utf-8'))
            except (AttributeError, TypeError):
                return str(value)

class Dict(List):
    """
    自定义Dict字段类型
    """
    pass