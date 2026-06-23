function sendMessage(){

let message=document.getElementById("message").value;

if(message==="") return;

let box=document.getElementById("chat-box");

box.innerHTML+=`
<div class="user">${message}</div>
`;

fetch("/chat",{

method:"POST",

headers:{
"Content-Type":"application/json"
},

body:JSON.stringify({
message:message
})

})

.then(response=>response.json())

.then(data=>{

box.innerHTML+=`
<div class="bot">${data.reply}</div>
`;

box.scrollTop=box.scrollHeight;

})

document.getElementById("message").value="";
}