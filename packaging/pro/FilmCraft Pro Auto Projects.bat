@echo off
rem FilmCraft Pro: set up new video folders by themselves (see "filmcraft-cli auto-projects").
rem For it to run at every sign-in: press Win+R, type shell:startup, and put a shortcut to this file there.
rem It looks in D:\Channels\<channel>\Video Clips\(Long Form and Shorts) and saves thumbnails to
rem D:\Project Folders\Photoshop and FilmCraft projects to D:\Project Folders\Premiere.
start "FilmCraft Pro Auto Projects" /min "%~dp0filmcraft-cli.exe" auto-projects "D:\Channels" --psd-dir "D:\Project Folders\Photoshop" --project-dir "D:\Project Folders\Premiere" --watch
