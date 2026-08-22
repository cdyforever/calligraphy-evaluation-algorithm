def check_var_type(_var, _type):
    return isinstance(_var, _type)


def check_list_type(_list, _type):
    for _item in _list:
        if not isinstance(_item, _type):
            return False
    return True


def check_list_length(_list, _num):
    return len(_list) == _num


def compare_list_length(_list_a, _list_b):
    return len(_list_a) == len(_list_b)