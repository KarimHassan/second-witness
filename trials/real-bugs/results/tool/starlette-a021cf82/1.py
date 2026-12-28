import re

import pytest

from starlette.convertors import Convertor
from starlette.routing import compile_path


def assert_string_convertors(convertors, names):
    # one entry per parameter name, each a StringConvertor instance
    assert set(convertors) == set(names)
    for name in names:
        assert isinstance(convertors[name], Convertor)
        assert type(convertors[name]).__name__ == "StringConvertor"


def test_returns_three_tuple_with_documented_types():
    result = compile_path("/{username:str}")
    assert isinstance(result, tuple)
    assert len(result) == 3  # (regex, format, convertors)
    regex, path_format, convertors = result
    assert isinstance(regex, re.Pattern)
    assert isinstance(path_format, str)
    assert isinstance(convertors, dict)


def test_documented_example_regex():
    regex, _, _ = compile_path("/{username:str}")
    # documented: "/" followed by named group "username" matching [^/]+
    assert "/(?P<username>[^/]+)" in regex.pattern


def test_documented_example_format():
    _, path_format, _ = compile_path("/{username:str}")
    # "/{username:str}" minus ":str" = "/{username}"
    assert path_format == "/{username}"


def test_documented_example_convertors():
    _, _, convertors = compile_path("/{username:str}")
    # one parameter, "username", of type str -> StringConvertor
    assert_string_convertors(convertors, ["username"])


@pytest.mark.parametrize("value", ["tom", "tom.smith", "user-1", "42"])
def test_string_parameter_captures_segment(value):
    regex, _, _ = compile_path("/{username:str}")
    match = regex.fullmatch("/" + value)
    assert match is not None
    # "/" + value, so group "username" = value
    assert match.groupdict() == {"username": value}


@pytest.mark.parametrize("path", ["/tom/smith", "/tom/", "tom"])
def test_string_parameter_full_match_rejects(path):
    regex, _, _ = compile_path("/{username:str}")
    # "/[^/]+" needs a leading "/" and allows no further "/"
    assert regex.fullmatch(path) is None


def test_multiple_parameters_with_literal_segments():
    regex, path_format, convertors = compile_path(
        "/users/{username:str}/posts/{slug:str}"
    )
    # remove each ":str" from the input
    assert path_format == "/users/{username}/posts/{slug}"
    assert_string_convertors(convertors, ["username", "slug"])
    match = regex.fullmatch("/users/tom/posts/hello")
    assert match is not None
    # segment after "users" = tom; segment after "posts" = hello
    assert match.groupdict() == {"username": "tom", "slug": "hello"}
    # literal "posts" differs from "pages"
    assert regex.fullmatch("/users/tom/pages/hello") is None


def test_static_path_has_no_convertors():
    regex, path_format, convertors = compile_path("/about")
    # no braces: format = input, zero parameters
    assert path_format == "/about"
    assert convertors == {}
    match = regex.fullmatch("/about")
    assert match is not None
    assert match.groupdict() == {}
    assert regex.fullmatch("/contact") is None


def test_host_string_format_and_convertors():
    _, path_format, convertors = compile_path("{subdomain}.mydomain.org")
    # no type suffix to remove: format = input
    assert path_format == "{subdomain}.mydomain.org"
    # one parameter, "subdomain"
    assert set(convertors) == {"subdomain"}
    assert isinstance(convertors["subdomain"], Convertor)


def test_host_string_regex_captures_subdomain():
    regex, _, _ = compile_path("{subdomain}.mydomain.org")
    match = regex.fullmatch("www.mydomain.org")
    assert match is not None
    # "www.mydomain.org" minus suffix ".mydomain.org" = "www"
    assert match.groupdict() == {"subdomain": "www"}


def test_host_string_literal_text_must_match():
    regex, _, _ = compile_path("{subdomain}.mydomain.org")
    # suffix ".example.com" differs from ".mydomain.org"
    assert regex.fullmatch("www.example.com") is None
    # "." in a host name is literal text, so "X" must not stand in for it
    assert regex.fullmatch("www.mydomainXorg") is None


# NOT SETTLED: the example regex has no ^ or $ anchors; should regex.match() on "/tom/extra" fail, or match the prefix "/tom"?
# NOT SETTLED: for a host string with a port, such as "{subdomain}.mydomain.org:8000", should the port be part of the regex and format, or be ignored?
