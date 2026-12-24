// Set-up page shown on the phone (http://phonehand.local/touch): plain white, so the camera finds the lit screen,
// and a black dot where the pen really touched, so the camera can measure the arm's error.  Sends nothing anywhere.
#pragma once
static const char TOUCH_PAGE[] PROGMEM = R"html(<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="theme-color" content="#ffffff"><meta name="color-scheme" content="light"><title>touch</title>
<style>html,body{margin:0;height:100%;background:#fff;overflow:hidden;touch-action:none;-webkit-user-select:none;user-select:none}
#d{position:fixed;width:20px;height:20px;margin:-10px 0 0 -10px;border-radius:50%;background:#000;display:none}</style>
<div id="d"></div><script>
const d=document.getElementById('d');
addEventListener('pointerdown',e=>{e.preventDefault();d.style.left=e.clientX+'px';d.style.top=e.clientY+'px';d.style.display='block'},{passive:false});
if(navigator.wakeLock)navigator.wakeLock.request('screen').catch(()=>{});
</script></html>)html";
