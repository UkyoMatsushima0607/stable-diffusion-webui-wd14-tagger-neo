// All global names and element ids start with tagger_neo / tagger-neo, so that
// this file can not clash with the javascript of the original extension.

/**
 * wait until element is loaded and returns
 * @param {string} selector
 * @param {number} timeout 
 * @param {Element} $rootElement
 * @returns {Promise<HTMLElement>}
 */
function taggerNeoWaitQuerySelector(selector, timeout = 60000, $rootElement = gradioApp()) {
    return new Promise((resolve, reject) => {
        const element = $rootElement.querySelector(selector)
        if (element) {
            return resolve(element)
        }

        let timeoutId

        const observer = new MutationObserver(() => {
            const element = $rootElement.querySelector(selector)
            if (!element) {
                return
            }

            if (timeoutId) {
                clearInterval(timeoutId)
            }

            observer.disconnect()
            resolve(element)
        })

        timeoutId = setTimeout(() => {
            observer.disconnect()
            reject(new Error(`timeout, cannot find element by '${selector}'`))
        }, timeout)

        observer.observe($rootElement, {
            childList: true,
            subtree: true
        })
    })
}

function tagger_neo_tag_clicked(tag, is_inverse) {
  // escaped characters
  const escapedTag = tag.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

  // add the tag to the selected textarea
  let $selectedTextarea;
  if (is_inverse) {
    $selectedTextarea = document.getElementById('tagger-neo-keep-tags');
  } else {
    $selectedTextarea = document.getElementById('tagger-neo-exclude-tags');
  }
  let value = $selectedTextarea.querySelector('textarea').value;
  // ignore if tag is already exist in textbox
  const listed = is_inverse ? tag : escapedTag;
  if (value.split(',').some(x => x.trim() == listed)) {
    return;
  }
  const emptyRegex = new RegExp(`^\\s*$`);
  if (!emptyRegex.test(value)) {
    value += ', ';
  }
  // besides setting the value an event needs to be triggered or the value isn't actually stored.
  // gradio 4 listens on the textarea itself, not on its wrapper
  // keep tags are plain text, exclude tags are regular expressions
  const $textarea = $selectedTextarea.querySelector('textarea');
  $textarea.value = value + (is_inverse ? tag : escapedTag);
  $textarea.dispatchEvent(new Event('input', { bubbles: true }));
}

// the gradio 4 ui of Forge Neo takes longer to build than the old 5s timeout,
// so start looking once the webui reports that the ui is there
onUiLoaded(() => {
    Promise.all([
        // option texts
        taggerNeoWaitQuerySelector('#tagger-neo-keep-tags'),
        taggerNeoWaitQuerySelector('#tagger-neo-exclude-tags'),
        taggerNeoWaitQuerySelector('#tagger-neo-search-tags'),
        taggerNeoWaitQuerySelector('#tagger-neo-replace-tags'),

        // tag-confident labels
        taggerNeoWaitQuerySelector('#tagger-neo-rating-confidences'),
        taggerNeoWaitQuerySelector('#tagger-neo-tag-confidences'),
        taggerNeoWaitQuerySelector('#tagger-neo-discard-tag-confidences')
    ]).then(elements => {

        const $keepTags = elements[0];
        const $excludeTags = elements[1];
        const $searchTags = elements[2];
        const $replaceTags = elements[3];
        const $ratingConfidents = elements[4];
        const $tagConfidents = elements[5];
        const $discardTagConfidents = elements[6];

        let $selectedTextarea = $keepTags;

        /**
         * @this {HTMLElement}
         * @param {MouseEvent} e
         * @listens document#click
         */
        function onClickTextarea(e) {
            $selectedTextarea = this;
        }

        $keepTags.addEventListener('click', onClickTextarea);
        $excludeTags.addEventListener('click', onClickTextarea);
        $searchTags.addEventListener('click', onClickTextarea);
        $replaceTags.addEventListener('click', onClickTextarea);

        /**
         * @this {HTMLElement}
         * @param {MouseEvent} e
         * @listens document#click
         */
        function onClickLabels(e) {
            // find clicked label item's wrapper element
            let tag = e.target.innerText;

            // when clicking unlucky, you get all tags and percentages. Prevent inserting those here.
            const multiTag = new RegExp(`\\n.*\\n`);
            if (tag.match(multiTag)) {
                return;
            }

            // when clicking on the dotted line or the percentage, you get the percentage as well. Don't include it in the tags.
            // use this fact to choose whether to insert in positive or negative. May require some getting used to, but saves
            // having to select the input field.
            const pctPattern = new RegExp(`\\n?([0-9.]+)%$`);
            let percentage = tag.match(pctPattern);
            if (percentage) {
                tag = tag.replace(pctPattern, '');
                if (tag == '') {
                    //percentage = percentage[1];
                    // could trigger a set Thresold value event
                    return;
                }
                // when clicking on athe dotted line, insert in either the exclude or replace list
                // when not clicking on the dotted line, insert in the additingal or search list
                if ($selectedTextarea == $keepTags) {
                    $selectedTextarea = $excludeTags;
                } else if ($selectedTextarea == $searchTags) {
                    $selectedTextarea = $replaceTags;
                }
            } else if ($selectedTextarea == $excludeTags) {
                $selectedTextarea = $keepTags;
            } else if ($selectedTextarea == $replaceTags) {
                $selectedTextarea = $searchTags;
            }

            let value = $selectedTextarea.querySelector('textarea').value;
            // except replace_tag because multiple can be replaced with the same
            if ($selectedTextarea != $replaceTags) {
                // ignore if tag is already exist in textbox
                const escapedTag = tag.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                const pattern = new RegExp(`(^|,)\\s{0,}${escapedTag}\\s{0,}($|,)`);
                if (pattern.test(value)) {
                    return;
                }
            }

            // besides setting the value an event needs to be triggered or the value isn't actually stored.
            const spaceOrAlreadyWithComma = new RegExp(`(^|.*,)\\s*$`);
            if (!spaceOrAlreadyWithComma.test(value)) {
                value += ', ';
            }
            // exclude and search tags are regular expressions
            if ($selectedTextarea == $excludeTags || $selectedTextarea == $searchTags) {
                tag = tag.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
            }
            const $textarea = $selectedTextarea.querySelector('textarea');
            $textarea.value = value + tag;
            $textarea.dispatchEvent(new Event('input', { bubbles: true }));

        }

        $tagConfidents.addEventListener('click', onClickLabels)
        $discardTagConfidents.addEventListener('click', onClickLabels)

    }).catch(err => {
        console.error(err)
    })
})
