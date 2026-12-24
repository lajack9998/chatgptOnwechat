// Set-up page shown on the phone (http://phonehand.local/touch): plain white, so the camera finds the lit screen,
// two squares at 1/4 and 3/4 of its width (is it the screen that was found, or a white phone's outline?), and a black
// dot where the pen really touched, so the camera can measure the arm's error.  Sends nothing anywhere.
#pragma once
static const char TOUCH_PAGE[] PROGMEM = R"html(<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="theme-color" content="#ffffff"><meta name="color-scheme" content="light"><title>touch</title>
<style>html,body{margin:0;height:100%;background:#fff;overflow:hidden;touch-action:none;-webkit-user-select:none;user-select:none}
#d{position:fixed;width:20px;height:20px;margin:-10px 0 0 -10px;border-radius:50%;background:#000;display:none}
.m{position:fixed;top:50%;width:18px;height:18px;margin:-9px 0 0 -9px;background:#000}</style>
<div class="m" style="left:25%"></div><div class="m" style="left:75%"></div><div id="d"></div><script>
const d=document.getElementById('d');
addEventListener('pointerdown',e=>{e.preventDefault();d.style.left=e.clientX+'px';d.style.top=e.clientY+'px';d.style.display='block'},{passive:false});
if(navigator.wakeLock)navigator.wakeLock.request('screen').catch(()=>{});
</script></html>)html";
