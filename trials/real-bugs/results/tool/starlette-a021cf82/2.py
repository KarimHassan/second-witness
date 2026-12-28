import re

import pytest

from starlette.convertors import Convertor
from starlette.routing import compile_path


def test_returns_three_tuple_of_documented_types():
    result = compile_path("/{username:str}")

    assert isinstance(result, tuple)
    assert len(result) == 3  # (regex, format, convertors)
    regex, path_format, convertors = result
    assert isinstance(regex, re.Pattern)
    assert isinstance(path_format, str)
    assert isinstance(convertors, dict)


def test_documented_example_format():
    _, path_format, _ = compile_path("/{username:str}")

    assert path_format == "/{username}"  # input with ":str" removed


def test_documented_example_convertors():
    _, _, convertors = compile_path("/{username:str}")

    assert set(convertors) == {"username"}  # the one parameter in the path
    assert isinstance(convertors["username"], Convertor)
    assert type(convertors["username"]).__name__ == "StringConvertor"  # documented
    assert convertors["username"].regex == "[^/]+"  # group body in documented regex


def test_documented_example_regex_contains_named_group():
    regex, _, _ = compile_path("/{username:str}")

    assert "/(?P<username>[^/]+)" in regex.pattern  # documented regex
    assert set(regex.groupindex) == {"username"}  # the one parameter


@pytest.mark.parametrize("username", ["tom", "alice-1", "a.b", "x"])
def test_regex_matches_and_captures_parameter(username):
    regex, _, _ = compile_path("/{username:str}")

    match = regex.fullmatch("/" + username)

    assert match is not None
    assert match.groupdict() == {"username": username}  # text after "/"


@pytest.mark.parametrize("path", ["/", "tom", "/tom/extra", "/tom/"])
def test_regex_does_not_fully_match_other_paths(path):
    regex, _, _ = compile_path("/{username:str}")

    # "/" is required, followed by one or more non-"/" characters
    assert regex.fullmatch(path) is None


def test_multiple_parameters():
    regex, path_format, convertors = compile_path(
        "/users/{username:str}/posts/{slug:str}"
    )

    assert path_format == "/users/{username}/posts/{slug}"  # types removed
    assert set(convertors) == {"username", "slug"}  # both parameters
    assert all(type(c).__name__ == "StringConvertor" for c in convertors.values())
    match = regex.fullmatch("/users/tom/posts/hello")
    assert match is not None
    assert match.groupdict() == {"username": "tom", "slug": "hello"}  # by position


def test_format_can_be_filled_with_parameter_values():
    _, path_format, _ = compile_path("/users/{username:str}")

    assert path_format.format(username="tom") == "/users/tom"  # substitution


def test_path_without_parameters():
    regex, path_format, convertors = compile_path("/about")

    assert path_format == "/about"  # nothing to replace
    assert convertors == {}  # no parameters
    assert regex.fullmatch("/about") is not None
    assert regex.fullmatch("/other") is None


def test_host_string_format_and_convertor_names():
    _, path_format, convertors = compile_path("{subdomain}.mydomain.org")

    assert path_format == "{subdomain}.mydomain.org"  # no type to remove
    assert set(convertors) == {"subdomain"}  # the one parameter
    assert isinstance(convertors["subdomain"], Convertor)


def test_host_string_regex_captures_subdomain():
    regex, _, _ = compile_path("{subdomain}.mydomain.org")

    match = regex.fullmatch("www.mydomain.org")

    assert match is not None
    assert match.groupdict() == {"subdomain": "www"}  # text before ".mydomain.org"


@pytest.mark.parametrize("host", ["www.mydomain.com", "wwwXmydomain.org", "www.mydomainXorg"])
def test_host_string_literal_text_must_match_exactly(host):
    regex, _, _ = compile_path("{subdomain}.mydomain.org")

    # literal ".mydomain.org" is absent from each of these hosts
    assert regex.fullmatch(host) is None


# LOOKS WRONG: the example regex "/(?P<username>[^/]+)" has no anchors, I would expect "^/(?P<username>[^/]+)$", because with `match` or `search` the shown form also accepts "/tom/extra".

# NOT SETTLED: a parameter without a type, as in "{subdomain}", has no stated default convertor; which one should it get?
# NOT SETTLED: for a host string with a port, such as "{subdomain}.mydomain.org:8000", should the port be part of the regex or be ignored?
