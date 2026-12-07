@echo off
rem FilmCraft Pro: set up new video folders by themselves (see "filmcraft-cli auto-projects").
rem For it to run at every sign-in: press Win+R, type shell:startup, and put a shortcut to this file there.
rem Change D:\Channels below if your channels live somewhere else.
start "FilmCraft Pro Auto Projects" /min "%~dp0filmcraft-cli.exe" auto-projects "D:\Channels" --watch
