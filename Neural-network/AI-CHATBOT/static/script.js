function sendMessage(){

    let msg = document.getElementById("msg").value;

    if(msg=="") return;

    let chatbox = document.getElementById("chatbox");

    chatbox.innerHTML +=
    `<div class="user-msg">${msg}</div>`;

    fetch("/get",{
        method:"POST",
        headers:{
            "Content-Type":
            "application/x-www-form-urlencoded"
        },
        body:"msg="+msg
    })

    .then(response=>response.json())

    .then(data=>{

        chatbox.innerHTML +=
        `<div class="bot-msg">${data.reply}</div>`;

        chatbox.scrollTop =
        chatbox.scrollHeight;
    });

    document.getElementById("msg").value="";
}